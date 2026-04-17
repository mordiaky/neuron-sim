#!/usr/bin/env python3
"""
Headless GPU-accelerated miniature brain simulator.
Uses PyTorch CUDA tensors for all computation.
Implements Hay 2011 L5b pyramidal neuron biophysics with d-lambda compartmentalization,
batched Hines solver, multi-region brain architecture, STDP learning, and memory testing.

Usage: python3 brain_sim.py
"""

import math
import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
DT = 0.025  # ms (same as NEURON standard dt)
CELSIUS = 34.0
QT = 2.3 ** ((CELSIUS - 21.0) / 10.0)  # ~3.2

E_NA = 53.0    # mV
E_K = -85.0    # mV
E_H = -45.0    # mV
E_CA = 132.5   # mV (Nernst at 2mM external, 0.0001 internal, 34C)
E_PAS = -75.0  # mV
V_REST = -75.0

RA = 100.0     # Ohm-cm
CM = 1.0       # uF/cm2
CA_REST = 1e-4 # mM

N_CHANNELS = 18  # BBP/Allen gold standard channel set
SWC_SOMA, SWC_AXON, SWC_BASAL, SWC_APICAL = 1, 2, 3, 4
SPIKE_THRESH = -20.0  # mV

# Channel density indices (18 channels):
# 0:  NaTs (transient Na, Nav1.2/1.6)
# 1:  NaTs2 (transient Na, AIS variant)
# 2:  NaP (persistent Na, Nav1.6 window current)
# 3:  SKv3.1 (Kv3.1, fast delayed rectifier — PV+ interneurons)
# 4:  K_Pst (Kv2.1-like persistent K)
# 5:  K_Tst (Kv4.2/4.3 A-type transient K, somatic)
# 6:  SK (KCa2, small-conductance Ca-activated K)
# 7:  Im (Kv7.2/7.3, M-current, muscarinic-suppressed)
# 8:  Kv2.1 (delayed rectifier K, slow inactivation)
# 9:  BK (KCa1.1, big-conductance Ca-activated K)
# 10: CaHVA (Cav1.2/1.3 L-type + Cav2.1 P/Q-type combined HVA)
# 11: CaLVA (Cav3.1/3.2 T-type, low-voltage activated)
# 12: Ih (HCN1/2, hyperpolarization-activated cation)
# 13: g_pas (passive leak)
# 14: Kir2.1 (inward rectifier K, MSN down state — Bhatt et al. 2005)
# 15: GIRK (Kir3.1/3.2, GABA_B-activated K — Luscher & Slesinger 2010)
# 16: Kv1 (Kv1.1/1.2, axonal delayed rectifier — Bhatt & Bhatt 2008)
# 17: Kv4d (Kv4.2 dendritic A-type, distinct kinetics from K_Tst — Migliore et al. 1999)

# Gate indices
N_GATES = 23
G_m_NaTs, G_h_NaTs = 0, 1
G_m_Nap, G_h_Nap = 2, 3
G_m_SKv3 = 4
G_m_KPst, G_h_KPst = 5, 6
G_m_KTst, G_h_KTst = 7, 8
G_m_SK = 9
G_m_Im = 10
G_m_Kv21 = 11
G_m_BK = 12
G_m_CaHVA, G_h_CaHVA = 13, 14
G_m_CaLVA, G_h_CaLVA = 15, 16
G_m_Ih = 17
G_m_Kir = 18     # Kir2.1
G_m_GIRK = 19    # GIRK (Kir3), activated by GABA_B G-protein cascade
G_m_Kv1, G_h_Kv1 = 20, 21  # Kv1 axonal (m*h gating)
G_m_Kv4d = 22    # Kv4 dendritic A-type

# Pre-compute synaptic decay factors
DECAY_AMPA = math.exp(-DT / 2.0)
DECAY_NMDA = math.exp(-DT / 100.0)  # 100ms decay (Wang 2002) for persistent activity
DECAY_GABA = math.exp(-DT / 6.0)
DECAY_GABA_B = math.exp(-DT / 200.0)  # GABA_B: ~200ms decay (slow metabotropic)
DECAY_MGLUR = math.exp(-DT / 500.0)   # mGluR1/5: ~500ms decay (IP3/Ca cascade)

# ──────────────────────────────────────────────────────────────────────────────
# Cell-type-specific biophysics (BBP/Allen gold standard, 18 channels)
# Density order: [NaTs1, NaTs2, Nap, SKv3, K_Pst, K_Tst, SK, Im,
#                 Kv2.1, BK, CaHVA, CaLVA, Ih, g_pas, Kir2.1, GIRK, Kv1, Kv4d]
# Units: mS/cm2
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class CellTypeConfig:
    soma_dens: List[float]
    axon_dens: List[float]
    apical_dens: List[float]
    basal_dens: List[float]
    n_comp: int
    morph_type: str          # 'swc', 'soma_axon_dend', 'purkinje'
    soma_diam: float = 15.0  # um
    soma_length: float = 20.0
    dend_total_length: float = 200.0
    dend_diam_prox: float = 3.0
    dend_diam_dist: float = 1.5
    axon_length: float = 30.0
    e_pas: float = -75.0     # mV, cell-type-specific resting potential
    cm: float = 1.0          # uF/cm2
    cm_dend: float = 1.0     # uF/cm2 for dendrites (Purkinje: 1.5)
    bg_rate: float = 2500.0  # Poisson background rate (inputs/s)
    bg_g: float = 1.5e-3     # Poisson event conductance (mS)
    swc_file: str = ''       # path to real reconstructed SWC morphology (NeuroMorpho.org)

CELL_TYPES: Dict[str, CellTypeConfig] = {
    # 18 channels: [NaTs1, NaTs2, Nap, SKv3, K_Pst, K_Tst, SK, Im,
    #               Kv2.1, BK, CaHVA, CaLVA, Ih, g_pas, Kir2.1, GIRK, Kv1, Kv4d]
    # Cm x2 for dendrites = BBP spine correction (cm_dend=2.0)

    # ── Cortical L5b pyramidal (Hay et al. 2011, BBP NMC portal) ──
    'ctx_l5b_pyr': CellTypeConfig(
        soma_dens=[800, 50, 1.5, 303, 0.11, 89.3, 8.4, 0, 15, 5, 0.994, 0.333, 0.2, 0.03, 0, 0.5, 0, 8.0],
        axon_dens=[2040, 0, 6.85, 693, 966, 81.2, 0, 5, 10, 0, 0.99, 8.7, 0, 0.03, 0, 0, 50.0, 0],
        apical_dens=[21.3, 15, 0, 0.261, 0, 11.4, 1.2, 0.143, 2, 3, 0.555, 18.7, 0.2, 0.0589, 0, 0.3, 0, 15.0],
        basal_dens=[15.0, 10, 0, 0.2, 0, 8.0, 1.0, 0.1, 1.5, 2, 0.4, 12.0, 0.15, 0.045, 0, 0.2, 0, 10.0],
        n_comp=200, morph_type='swc', cm_dend=2.0,
        bg_rate=3800.0, bg_g=1.5e-3,
        swc_file='hay2011_swc.js',  # Hay et al. 2011 L5b thick-tufted pyramidal
    ),
    # ── PV+ fast-spiking interneuron (Hu et al. 2014, Goldberg et al. 2008) ──
    'pv_fsi': CellTypeConfig(
        soma_dens=[1200, 80, 0, 900, 2.0, 5.0, 0.5, 0, 30, 0.5, 0.1, 0.05, 0, 0.05, 0, 0, 0, 0],
        axon_dens=[2500, 0, 0, 1200, 50, 10, 0, 0, 20, 0, 0.05, 0.02, 0, 0.05, 0, 0, 30.0, 0],
        apical_dens=[50, 30, 0, 10, 0, 2, 0.3, 0, 3, 0, 0.05, 0.02, 0, 0.06, 0, 0, 0, 0],
        basal_dens=[50, 30, 0, 10, 0, 2, 0.3, 0, 3, 0, 0.05, 0.02, 0, 0.06, 0, 0, 0, 0],
        n_comp=40, morph_type='swc',
        soma_diam=10.0, soma_length=15.0, dend_total_length=150.0,
        dend_diam_prox=2.0, dend_diam_dist=1.0, e_pas=-70.0,
        bg_rate=5000.0, bg_g=9.0e-3,
        swc_file='pv_basket.swc',  # NeuroMorpho.org: Sjostrom L5 PV basket cell
    ),
    # ── CA3 pyramidal (Traub 1991, Migliore 1995) — burst-prone ──
    'ca3_pyr': CellTypeConfig(
        soma_dens=[600, 40, 4.0, 200, 0.15, 60, 6.0, 3.0, 12, 4, 1.5, 2.0, 1.0, 0.03, 0, 0.5, 0, 5.0],
        axon_dens=[1800, 0, 5.0, 500, 800, 60, 0, 3, 8, 0, 0.8, 5.0, 0, 0.03, 0, 0, 40.0, 0],
        apical_dens=[25, 18, 0.5, 0.3, 0, 8, 1.0, 0.2, 2, 2.5, 0.8, 12.0, 1.5, 0.05, 0, 0.3, 0, 12.0],
        basal_dens=[18, 12, 0.3, 0.2, 0, 6, 0.8, 0.15, 1.5, 2, 0.5, 8.0, 0.8, 0.04, 0, 0.2, 0, 8.0],
        n_comp=100, morph_type='swc', cm_dend=2.0,
        soma_diam=20.0, soma_length=25.0, dend_total_length=400.0,
        dend_diam_prox=3.0, dend_diam_dist=1.2,
        bg_rate=17000.0, bg_g=1.5e-3,
        swc_file='ca3_pyr.swc',  # NeuroMorpho.org: Turner CA3 pyramidal (n400)
    ),
    # ── CA1 pyramidal (Magee 1998) — Ih gradient soma→distal 16x ──
    'ca1_pyr': CellTypeConfig(
        soma_dens=[500, 35, 1.0, 180, 0.1, 50, 5.0, 2.5, 10, 3, 0.8, 0.5, 0.5, 0.03, 0, 0.5, 0, 6.0],
        axon_dens=[1600, 0, 4.0, 400, 700, 50, 0, 2, 7, 0, 0.5, 3.0, 0, 0.03, 0, 0, 35.0, 0],
        apical_dens=[18, 12, 0, 0.2, 0, 8, 0.8, 0.12, 1.5, 2, 0.4, 10.0, 0.5, 0.05, 0, 0.3, 0, 15.0],
        basal_dens=[12, 8, 0, 0.15, 0, 5, 0.6, 0.1, 1, 1.5, 0.3, 6.0, 0.3, 0.04, 0, 0.2, 0, 8.0],
        n_comp=100, morph_type='swc', cm_dend=2.0,
        soma_diam=18.0, soma_length=22.0, dend_total_length=400.0,
        dend_diam_prox=2.5, dend_diam_dist=1.0,
        bg_rate=22000.0, bg_g=1.5e-3,
        swc_file='ca1_pyr.swc',  # NeuroMorpho.org: Amaral CA1 pyramidal (c12861)
    ),
    # ── DG granule (Schmidt-Hieber 2004) — sparse firing ──
    'dg_granule': CellTypeConfig(
        soma_dens=[300, 20, 0.3, 120, 0.05, 30, 3.0, 1.0, 8, 1, 0.3, 0.8, 0.1, 0.02, 0, 0.3, 0, 3.0],
        axon_dens=[1200, 0, 2.0, 350, 400, 40, 0, 1, 5, 0, 0.2, 2.0, 0, 0.02, 0, 0, 20.0, 0],
        apical_dens=[8, 5, 0, 0.1, 0, 4, 0.5, 0.05, 0.8, 0.5, 0.15, 3.0, 0.05, 0.03, 0, 0.2, 0, 5.0],
        basal_dens=[8, 5, 0, 0.1, 0, 4, 0.5, 0.05, 0.8, 0.5, 0.15, 3.0, 0.05, 0.03, 0, 0.2, 0, 5.0],
        n_comp=20, morph_type='swc',
        soma_diam=8.0, soma_length=10.0, dend_total_length=100.0,
        dend_diam_prox=1.5, dend_diam_dist=0.8, e_pas=-80.0,
        bg_rate=3000.0, bg_g=1.0e-3,
        swc_file='dg_granule.swc',  # NeuroMorpho.org: Vuksic DG granule (GranuleCell-Nr1)
    ),
    # ── Thalamic relay (McCormick 1992, Destexhe 1998) — burst/tonic ──
    'thal_relay': CellTypeConfig(
        soma_dens=[400, 25, 0.5, 150, 0.1, 20, 4.0, 0.5, 8, 2, 0.5, 8.0, 4.0, 0.025, 0.5, 0.8, 0, 2.0],
        axon_dens=[1500, 0, 3.0, 400, 500, 30, 0, 2, 6, 0, 0.3, 4.0, 0, 0.025, 0, 0, 25.0, 0],
        apical_dens=[10, 7, 0, 0.15, 0, 5, 0.6, 0.08, 1, 1, 0.3, 15.0, 3.0, 0.04, 0.3, 0.5, 0, 4.0],
        basal_dens=[10, 7, 0, 0.15, 0, 5, 0.6, 0.08, 1, 1, 0.3, 15.0, 3.0, 0.04, 0.3, 0.5, 0, 4.0],
        n_comp=60, morph_type='soma_axon_dend',
        soma_diam=25.0, soma_length=30.0, dend_total_length=300.0,
        dend_diam_prox=2.5, dend_diam_dist=1.2,
        bg_rate=18000.0, bg_g=2.5e-3,
    ),
    # ── Thalamic reticular (Destexhe 1996) — oscillatory bursting ──
    'thal_retic': CellTypeConfig(
        soma_dens=[500, 30, 0.8, 200, 0.12, 25, 5.0, 0.3, 10, 2.5, 0.8, 15.0, 5.0, 0.03, 0.3, 0.5, 0, 2.0],
        axon_dens=[1800, 0, 4.0, 500, 600, 40, 0, 2, 8, 0, 0.5, 8.0, 0, 0.03, 0, 0, 20.0, 0],
        apical_dens=[15, 10, 0, 0.2, 0, 6, 0.8, 0.05, 1.5, 1.5, 0.5, 25.0, 4.0, 0.045, 0.2, 0.3, 0, 3.0],
        basal_dens=[15, 10, 0, 0.2, 0, 6, 0.8, 0.05, 1.5, 1.5, 0.5, 25.0, 4.0, 0.045, 0.2, 0.3, 0, 3.0],
        n_comp=40, morph_type='soma_axon_dend',
        soma_diam=20.0, soma_length=25.0, dend_total_length=200.0,
        dend_diam_prox=2.0, dend_diam_dist=1.0,
        bg_rate=10000.0, bg_g=2.5e-3,
    ),
    # ── D1/D2 MSN (Wolf 2005, Gruber 2003) — Kir2.1 down state ──
    'msn': CellTypeConfig(
        soma_dens=[250, 15, 0.2, 80, 2.0, 120, 2.0, 0.5, 5, 1, 0.4, 3.0, 0.3, 0.025, 50.0, 0, 0, 3.0],
        axon_dens=[1000, 0, 1.5, 250, 50, 60, 0, 1, 4, 0, 0.2, 1.5, 0, 0.025, 5.0, 0, 15.0, 0],
        apical_dens=[6, 4, 0, 0.08, 1.0, 40, 0.3, 0.03, 0.5, 0.5, 0.2, 5.0, 0.15, 0.035, 25.0, 0, 0, 8.0],
        basal_dens=[6, 4, 0, 0.08, 1.0, 40, 0.3, 0.03, 0.5, 0.5, 0.2, 5.0, 0.15, 0.035, 25.0, 0, 0, 8.0],
        n_comp=60, morph_type='swc',
        soma_diam=12.0, soma_length=15.0, dend_total_length=300.0,
        dend_diam_prox=1.5, dend_diam_dist=0.8, e_pas=-90.0,
        bg_rate=200.0, bg_g=1.0e-3,
        swc_file='msn.swc',  # NeuroMorpho.org: Lai striatal MSN (WT-MSN1)
    ),
    # ── GPi (Mercer 2007) — tonic 60-80Hz pacemaker ──
    'gpi': CellTypeConfig(
        soma_dens=[550, 35, 2.5, 250, 0.1, 40, 4.0, 1.5, 12, 3, 0.6, 1.5, 3.5, 0.03, 1.0, 0.3, 0, 2.0],
        axon_dens=[1700, 0, 4.0, 500, 600, 50, 0, 3, 8, 0, 0.4, 2.0, 0, 0.03, 0, 0, 20.0, 0],
        apical_dens=[12, 8, 0, 0.15, 0, 5, 0.5, 0.1, 1.2, 1, 0.3, 3.0, 1.5, 0.04, 0.5, 0.2, 0, 3.0],
        basal_dens=[12, 8, 0, 0.15, 0, 5, 0.5, 0.1, 1.2, 1, 0.3, 3.0, 1.5, 0.04, 0.5, 0.2, 0, 3.0],
        n_comp=40, morph_type='soma_axon_dend',
        soma_diam=18.0, soma_length=20.0, dend_total_length=200.0,
        dend_diam_prox=2.0, dend_diam_dist=1.0,
        bg_rate=15000.0, bg_g=4.0e-3,
    ),
    # ── Amygdala pyramidal (Bhatt 2009) — more excitable than cortical ──
    'amyg_pyr': CellTypeConfig(
        soma_dens=[900, 60, 2.0, 250, 0.1, 70, 6.0, 1.5, 12, 4, 0.8, 1.0, 0.5, 0.028, 0, 0.3, 0, 6.0],
        axon_dens=[2200, 0, 7.0, 650, 900, 75, 0, 4, 9, 0, 0.9, 6.0, 0, 0.028, 0, 0, 30.0, 0],
        apical_dens=[25, 18, 0.3, 0.3, 0, 10, 1.0, 0.15, 2, 2.5, 0.5, 12.0, 0.3, 0.05, 0, 0.2, 0, 10.0],
        basal_dens=[18, 12, 0.2, 0.2, 0, 7, 0.8, 0.1, 1.5, 2, 0.35, 8.0, 0.2, 0.04, 0, 0.2, 0, 7.0],
        n_comp=80, morph_type='swc', cm_dend=2.0,
        swc_file='amyg_pyr_morph.swc',  # NeuroMorpho.org: Michaelson BLA pyramidal
        soma_diam=16.0, soma_length=20.0, dend_total_length=350.0,
        dend_diam_prox=2.5, dend_diam_dist=1.2,
        bg_rate=3.0, bg_g=0.3e-3,
    ),
    # ── Purkinje (Raman 1999, De Schutter 1994) — 40-80Hz spontaneous ──
    'purkinje': CellTypeConfig(
        soma_dens=[1500, 100, 3.0, 500, 0.15, 60, 8.0, 0, 20, 15, 3.0, 1.0, 1.0, 0.03, 0, 0, 0, 0],
        axon_dens=[3000, 0, 8.0, 1000, 1200, 100, 0, 5, 15, 0, 1.5, 5.0, 0, 0.03, 0, 0, 60.0, 0],
        apical_dens=[30, 20, 0, 0.3, 0, 15, 2.0, 0, 3, 8, 2.5, 10.0, 0.5, 0.06, 0, 0, 0, 0],
        basal_dens=[30, 20, 0, 0.3, 0, 15, 2.0, 0, 3, 8, 2.5, 10.0, 0.5, 0.06, 0, 0, 0, 0],
        n_comp=200, morph_type='swc', cm_dend=1.5,
        soma_diam=22.0, soma_length=25.0, dend_total_length=800.0,
        dend_diam_prox=4.0, dend_diam_dist=0.8,
        bg_rate=120000.0, bg_g=2.0e-3,
        swc_file='purkinje.swc',  # NeuroMorpho.org: Dusart Purkinje (Purkinje-slice-ageP35-2)
    ),
    # ── Cerebellar granule (D'Angelo 2001) — sparse 5-20Hz ──
    'cb_granule': CellTypeConfig(
        soma_dens=[350, 20, 0.5, 150, 0.08, 25, 2.5, 0.5, 6, 1, 0.3, 4.0, 0.1, 0.02, 0.5, 0.2, 0, 2.0],
        axon_dens=[1400, 0, 3.0, 400, 500, 40, 0, 1, 5, 0, 0.2, 2.0, 0, 0.02, 0, 0, 15.0, 0],
        apical_dens=[10, 6, 0, 0.1, 0, 3, 0.3, 0.05, 0.5, 0.3, 0.15, 5.0, 0.05, 0.03, 0.3, 0.1, 0, 3.0],
        basal_dens=[10, 6, 0, 0.1, 0, 3, 0.3, 0.05, 0.5, 0.3, 0.15, 5.0, 0.05, 0.03, 0.3, 0.1, 0, 3.0],
        n_comp=10, morph_type='soma_axon_dend',
        soma_diam=6.0, soma_length=8.0, dend_total_length=30.0,
        dend_diam_prox=1.0, dend_diam_dist=0.5, e_pas=-80.0,
        bg_rate=80.0, bg_g=0.4e-3,
    ),
    # ── DCN (Uusisaari 2007) — tonic 20-50Hz pacemaker ──
    'dcn': CellTypeConfig(
        soma_dens=[500, 30, 0.8, 200, 0.1, 35, 3.5, 1.0, 10, 2.5, 0.5, 1.2, 1.5, 0.028, 0.5, 0.3, 0, 2.0],
        axon_dens=[1600, 0, 4.0, 450, 550, 45, 0, 2, 7, 0, 0.3, 2.0, 0, 0.028, 0, 0, 18.0, 0],
        apical_dens=[12, 8, 0, 0.12, 0, 5, 0.4, 0.08, 1, 1, 0.25, 3.5, 0.8, 0.04, 0.3, 0.2, 0, 3.0],
        basal_dens=[12, 8, 0, 0.12, 0, 5, 0.4, 0.08, 1, 1, 0.25, 3.5, 0.8, 0.04, 0.3, 0.2, 0, 3.0],
        n_comp=40, morph_type='soma_axon_dend',
        soma_diam=18.0, soma_length=22.0, dend_total_length=200.0,
        dend_diam_prox=2.0, dend_diam_dist=1.0,
        bg_rate=15000.0, bg_g=5.0e-3,
    ),
    # ── SST+ Martinotti (Urban-Ciecko 2016) — dendrite-targeting, 10-30Hz ──
    'sst': CellTypeConfig(
        soma_dens=[500, 30, 1.5, 150, 0.2, 40, 8.0, 2.0, 8, 2, 0.5, 2.0, 2.0, 0.04, 0, 0.3, 0, 3.0],
        axon_dens=[1500, 0, 3.0, 400, 300, 40, 0, 2, 6, 0, 0.3, 3.0, 0, 0.04, 0, 0, 15.0, 0],
        apical_dens=[15, 10, 0, 0.15, 0, 5, 1.0, 0.1, 1, 1, 0.3, 5.0, 1.5, 0.05, 0, 0.2, 0, 4.0],
        basal_dens=[15, 10, 0, 0.15, 0, 5, 1.0, 0.1, 1, 1, 0.3, 5.0, 1.5, 0.05, 0, 0.2, 0, 4.0],
        n_comp=40, morph_type='swc',
        soma_diam=12.0, soma_length=15.0, dend_total_length=200.0,
        dend_diam_prox=2.0, dend_diam_dist=1.0, e_pas=-72.0,
        bg_rate=2500.0, bg_g=0.8e-3,
        swc_file='l23_interneuron.swc',  # NeuroMorpho.org: Markram L2/3 basket (MTC050800B)
    ),
    # ── Cortical L2/3 pyramidal (Ramaswamy & Markram 2015) ──
    'ctx_l23_pyr': CellTypeConfig(
        soma_dens=[500, 30, 1.0, 200, 0.1, 60, 6.0, 2.0, 10, 3, 0.6, 0.3, 0.1, 0.025, 0, 0.3, 0, 8.0],
        axon_dens=[1600, 0, 5.0, 500, 700, 60, 0, 3, 8, 0, 0.5, 4.0, 0, 0.025, 0, 0, 30.0, 0],
        apical_dens=[15, 10, 0, 0.2, 0, 8, 0.8, 0.1, 1.5, 2, 0.4, 10.0, 0.1, 0.045, 0, 0.2, 0, 12.0],
        basal_dens=[10, 7, 0, 0.15, 0, 5, 0.6, 0.08, 1, 1.5, 0.3, 6.0, 0.08, 0.04, 0, 0.15, 0, 8.0],
        n_comp=150, morph_type='swc', cm_dend=2.0,
        soma_diam=12.0, soma_length=18.0, dend_total_length=300.0,
        dend_diam_prox=2.0, dend_diam_dist=0.8,
        bg_rate=4000.0, bg_g=1.5e-3,
        swc_file='l23_pyr.swc',  # NeuroMorpho.org: Markram L5 pyramidal (C060202A1)
    ),
    # ── VIP+ interneuron (Prönneke et al. 2015, He et al. 2016) ──
    # Disinhibitory: VIP→SST (inhibits the inhibitor), irregular spiking,
    # high input resistance, bipolar morphology, 5-20 Hz
    'vip': CellTypeConfig(
        soma_dens=[450, 25, 0.5, 100, 0.1, 30, 5.0, 1.0, 6, 1.5, 0.3, 1.5, 1.0, 0.035, 0, 0.2, 0, 3.0],
        axon_dens=[1400, 0, 2.5, 350, 300, 30, 0, 1.5, 5, 0, 0.2, 2.0, 0, 0.035, 0, 0, 12.0, 0],
        apical_dens=[12, 8, 0, 0.12, 0, 4, 0.6, 0.08, 1, 0.8, 0.2, 3.0, 0.8, 0.04, 0, 0.15, 0, 3.0],
        basal_dens=[12, 8, 0, 0.12, 0, 4, 0.6, 0.08, 1, 0.8, 0.2, 3.0, 0.8, 0.04, 0, 0.15, 0, 3.0],
        n_comp=30, morph_type='swc',
        soma_diam=10.0, soma_length=12.0, dend_total_length=120.0,
        dend_diam_prox=1.5, dend_diam_dist=0.6, e_pas=-70.0,
        bg_rate=20.0, bg_g=0.8e-3,
        swc_file='l23_interneuron.swc',  # NeuroMorpho.org: Markram L2/3 interneuron
    ),
    # ── Cortical L4 spiny stellate (Staiger et al. 2004, Ramaswamy & Markram 2015) ──
    # Primary thalamic input layer, no apical tuft, radial dendrites, regular spiking
    'ctx_l4_ss': CellTypeConfig(
        soma_dens=[600, 35, 0.8, 220, 0.1, 70, 5.0, 1.5, 10, 3, 0.5, 0.5, 0.15, 0.028, 0, 0.3, 0, 6.0],
        axon_dens=[1800, 0, 4.0, 550, 750, 65, 0, 3, 8, 0, 0.4, 3.0, 0, 0.028, 0, 0, 25.0, 0],
        apical_dens=[18, 12, 0, 0.2, 0, 10, 0.8, 0.1, 1.5, 2, 0.4, 8.0, 0.1, 0.04, 0, 0.2, 0, 10.0],
        basal_dens=[18, 12, 0, 0.2, 0, 10, 0.8, 0.1, 1.5, 2, 0.4, 8.0, 0.1, 0.04, 0, 0.2, 0, 10.0],
        n_comp=80, morph_type='swc', cm_dend=2.0,
        soma_diam=14.0, soma_length=16.0, dend_total_length=250.0,
        dend_diam_prox=2.0, dend_diam_dist=0.8,
        bg_rate=70000.0, bg_g=2.0e-3,
        swc_file='l4_stellate.swc',  # NeuroMorpho.org: Markram L4 basket (C070600A2)
    ),
    # ── Subthalamic nucleus (Gillies & Willshaw 2006, Terman et al. 2002) ──
    # Glutamatergic, tonic ~15-25Hz, receives GPe input, projects to GPi
    # High Ih + CaLVA for autonomous pacemaking and rebound bursting
    'stn': CellTypeConfig(
        soma_dens=[450, 30, 1.5, 180, 0.1, 30, 5.0, 1.0, 10, 3, 0.8, 3.0, 3.0, 0.028, 0, 0.3, 0, 2.0],
        axon_dens=[1500, 0, 4.0, 450, 500, 40, 0, 2, 7, 0, 0.4, 2.0, 0, 0.028, 0, 0, 20.0, 0],
        apical_dens=[10, 7, 0, 0.12, 0, 5, 0.5, 0.08, 1, 1, 0.4, 6.0, 2.0, 0.04, 0, 0.2, 0, 3.0],
        basal_dens=[10, 7, 0, 0.12, 0, 5, 0.5, 0.08, 1, 1, 0.4, 6.0, 2.0, 0.04, 0, 0.2, 0, 3.0],
        n_comp=40, morph_type='soma_axon_dend',
        soma_diam=15.0, soma_length=20.0, dend_total_length=200.0,
        dend_diam_prox=2.0, dend_diam_dist=1.0,
        bg_rate=8000.0, bg_g=2.0e-3,
    ),
    # ── Entorhinal cortex L2 stellate (Pastoll et al. 2013, Giocomo & Bhatt 2007) ──
    # Grid-cell-like properties, strong Ih (theta resonance), projects to DG/CA3/CA1
    'ec_stellate': CellTypeConfig(
        soma_dens=[550, 35, 1.5, 200, 0.1, 50, 5.0, 2.0, 10, 3, 0.6, 1.0, 3.0, 0.025, 0, 0.3, 0, 5.0],
        axon_dens=[1700, 0, 5.0, 500, 700, 55, 0, 3, 8, 0, 0.5, 3.0, 0, 0.025, 0, 0, 25.0, 0],
        apical_dens=[15, 10, 0, 0.2, 0, 8, 0.8, 0.12, 1.5, 2, 0.4, 6.0, 2.5, 0.04, 0, 0.2, 0, 8.0],
        basal_dens=[12, 8, 0, 0.15, 0, 6, 0.6, 0.1, 1, 1.5, 0.3, 4.0, 2.0, 0.035, 0, 0.15, 0, 6.0],
        n_comp=80, morph_type='soma_axon_dend', cm_dend=2.0,
        soma_diam=15.0, soma_length=18.0, dend_total_length=300.0,
        dend_diam_prox=2.0, dend_diam_dist=0.8,
        bg_rate=100000.0, bg_g=2.0e-3,
    ),
}


# ──────────────────────────────────────────────────────────────────────────────
# Helper: exprel(x) = x / (exp(x) - 1), safe at x=0
# ──────────────────────────────────────────────────────────────────────────────
def exprel(x: torch.Tensor) -> torch.Tensor:
    safe = torch.abs(x) > 1e-6
    ex = torch.exp(x.clamp(-80, 80))
    return torch.where(safe, x / (ex - 1.0), 1.0 - x / 2.0)


# ──────────────────────────────────────────────────────────────────────────────
# SWC Parser
# ──────────────────────────────────────────────────────────────────────────────
def parse_swc_js(filepath: str) -> List[Tuple]:
    with open(filepath, 'r') as f:
        text = f.read()
    match = re.search(r'\[\s*\n(.*?)\n\s*\];', text, re.DOTALL)
    if not match:
        raise ValueError("Could not find SWC array in file")
    rows = re.findall(r'\[([^\]]+)\]', match.group(1))
    data = []
    for row in rows:
        vals = [v.strip() for v in row.split(',')]
        data.append((int(vals[0]), int(vals[1]),
                      float(vals[2]), float(vals[3]), float(vals[4]),
                      float(vals[5]), int(vals[6])))
    return data


def parse_swc_standard(filepath: str) -> List[Tuple]:
    """Parse standard SWC files (NeuroMorpho.org format).
    Returns list of (id, type, x, y, z, radius, parent_id) tuples."""
    data = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            vals = line.split()
            if len(vals) >= 7:
                data.append((int(vals[0]), int(vals[1]),
                              float(vals[2]), float(vals[3]), float(vals[4]),
                              float(vals[5]), int(vals[6])))
    return data


# ──────────────────────────────────────────────────────────────────────────────
# D-lambda compartmentalization
# ──────────────────────────────────────────────────────────────────────────────
def build_compartments_from_swc(swc_data, target_ncomp: int = 200):
    id_to_idx = {row[0]: i for i, row in enumerate(swc_data)}
    children_map = {}
    for row in swc_data:
        if row[6] > 0:
            children_map.setdefault(row[6], []).append(row[0])

    segments = []
    point_to_seg = {}
    visited = set()

    soma_points = [r for r in swc_data if r[1] == SWC_SOMA]
    soma_ids = [r[0] for r in soma_points]
    segments.append({'parent': -1, 'type': SWC_SOMA, 'points': soma_points})
    for sid in soma_ids:
        point_to_seg[sid] = 0
        visited.add(sid)

    queue = []
    for sid in soma_ids:
        for cid in children_map.get(sid, []):
            if cid not in visited:
                queue.append((cid, 0))

    while queue:
        start_id, parent_seg = queue.pop(0)
        if start_id in visited:
            continue
        seg_points = []
        current = start_id
        while True:
            if current in visited:
                break
            row = swc_data[id_to_idx[current]]
            seg_points.append(row)
            visited.add(current)
            point_to_seg[current] = len(segments)
            kids = [k for k in children_map.get(current, []) if k not in visited]
            if len(kids) == 1:
                current = kids[0]
            else:
                for kid in kids:
                    queue.append((kid, len(segments)))
                break
        if seg_points:
            segments.append({'parent': parent_seg, 'type': seg_points[0][1], 'points': seg_points})

    compartments = []
    seg_to_comp_range = {}
    d_lambda_factor = 0.1

    for seg_idx, seg in enumerate(segments):
        pts = seg['points']
        if len(pts) < 2:
            r = pts[0][5]
            diam = max(2.0 * r, 0.2)
            length = 20.0 if seg['type'] == SWC_SOMA else max(1.0, diam)
            if seg['type'] == SWC_SOMA:
                diam = max(diam, 15.0)
        else:
            total_len = sum(math.sqrt(sum((pts[i][j] - pts[i-1][j])**2 for j in (2,3,4)))
                           for i in range(1, len(pts)))
            total_len = max(total_len, 1.0)
            diam = max(sum(2.0 * p[5] for p in pts) / len(pts), 0.2)
            length = total_len

        if seg['type'] == SWC_SOMA:
            n_comp = 1
        else:
            g_pas = 0.04e-3
            lam = max(math.sqrt(1e4 * max(diam, 0.2) * 1e-4 / (4.0 * RA * g_pas)) * 1e-1, 10.0)
            n_comp = min(max(1, int(length / (d_lambda_factor * lam) + 0.999)), 20)

        comp_len = length / n_comp
        start_comp = len(compartments)
        for c in range(n_comp):
            parent_comp = start_comp + c - 1 if c > 0 else -1
            if c == 0 and seg['parent'] >= 0:
                pr = seg_to_comp_range.get(seg['parent'])
                if pr is not None:
                    parent_comp = pr[1] - 1
            area = max(math.pi * diam * 1e-4 * comp_len * 1e-4, 1e-10)
            compartments.append({'parent': parent_comp, 'diam': diam, 'length': comp_len,
                                 'type': seg['type'], 'area': area})
        seg_to_comp_range[seg_idx] = (start_comp, start_comp + n_comp)

    if len(compartments) > target_ncomp * 1.5:
        step = max(1, len(compartments) // target_ncomp)
        kept = list(range(0, len(compartments), step))[:target_ncomp]
        kept_set = set(kept)
        # Ensure the root (compartment 0, parent=-1) is always kept so the tree is valid.
        if 0 not in kept_set:
            kept = [0] + kept
            kept_set.add(0)
        old_to_new = {old: new for new, old in enumerate(kept)}
        new_comps = []
        for new_idx, old_idx in enumerate(kept):
            c = compartments[old_idx].copy()
            # Walk up the parent chain through SKIPPED compartments, absorbing their
            # length and area so total membrane surface is preserved (Rall's cable
            # equivalence). Stop when we hit another kept compartment or root.
            p = c['parent']
            absorbed_len = 0.0
            absorbed_area = 0.0
            while p >= 0 and p not in kept_set:
                absorbed_len += compartments[p]['length']
                absorbed_area += compartments[p]['area']
                p = compartments[p]['parent']
            c['length'] += absorbed_len
            c['area'] += absorbed_area
            c['parent'] = old_to_new.get(p, -1) if p >= 0 else -1
            new_comps.append(c)
        compartments = new_comps

    return compartments


def build_cell_compartments(config: CellTypeConfig) -> List[Dict]:
    """Build cell-type-specific compartment morphology with branching dendritic trees.
    Uses balanced binary branching (depth ~log2(n)) for efficient Hines solving."""
    comps = []
    sd, sl = config.soma_diam, config.soma_length
    dp, dd = config.dend_diam_prox, config.dend_diam_dist

    def _make_comp(parent, diam, length, comp_type):
        return {'parent': parent, 'diam': diam, 'length': length,
                'type': comp_type, 'area': math.pi * diam * 1e-4 * length * 1e-4}

    # Compartment 0: soma
    comps.append(_make_comp(-1, sd, sl, SWC_SOMA))

    if config.morph_type in ('soma_axon_dend', 'purkinje'):
        # Compartment 1: axon initial segment
        comps.append(_make_comp(0, 1.0, config.axon_length, SWC_AXON))

        n_dend = config.n_comp - 2
        if n_dend <= 0:
            return comps

        seg_len = config.dend_total_length / n_dend

        if config.morph_type == 'purkinje':
            # Purkinje: planar fan-out — 3 primary, each bifurcates 3x = 24 terminal branches
            n_roots = 3
        else:
            # General: 4 primary dendritic branches from soma
            n_roots = min(4, n_dend)

        # Build balanced binary dendritic tree
        # Indices 0..n_roots-1 are primary branches (parent = soma = comp 0)
        # For i >= n_roots: parent_dend = (i - n_roots) // 2
        for i in range(n_dend):
            if i < n_roots:
                parent_comp = 0  # primary branches from soma
            else:
                parent_dend_idx = (i - n_roots) // 2
                parent_comp = parent_dend_idx + 2  # +2 for soma and axon

            # Taper diameter from proximal to distal based on tree depth
            # Depth in binary tree: ~log2(i+1)
            depth = max(0, math.log2(max(1, i + 1)))
            max_depth = max(1, math.log2(max(1, n_dend)))
            frac = min(1.0, depth / max_depth)
            d = dp + (dd - dp) * frac
            d = max(d, dd)

            comps.append(_make_comp(parent_comp, d, seg_len, SWC_APICAL))

    return comps[:config.n_comp]


# ──────────────────────────────────────────────────────────────────────────────
# Channel kinetics (vectorized PyTorch)
# ──────────────────────────────────────────────────────────────────────────────
class ChannelKinetics:

    @staticmethod
    def nats_gates(V):
        # alpha = 0.182 * vtrap(-(V+32), 6); beta = 0.124 * vtrap(V+32, 6)
        # vtrap(x, y) = y * exprel(x/y)
        am = QT * 0.182 * 6.0 * exprel(-(V + 32.0) / 6.0)
        bm = QT * 0.124 * 6.0 * exprel((V + 32.0) / 6.0)
        tau_m = 1.0 / (am + bm)
        m_inf = am * tau_m
        # h gate: inactivation, alpha drives h->0 at depolarized V
        ah = QT * 0.015 * 6.0 * exprel((V + 60.0) / 6.0)
        bh = QT * 0.015 * 6.0 * exprel(-(V + 60.0) / 6.0)
        tau_h = 1.0 / (ah + bh)
        h_inf = ah * tau_h
        return m_inf, tau_m, h_inf, tau_h

    @staticmethod
    def nap_gates(V):
        # BBP Nap_Et2 canonical (Magistretti & Alonso 1999, Hay et al. 2011)
        # m_inf and h_inf given as Boltzmann sigmoids; tau derived from rate constants.
        m_inf = 1.0 / (1.0 + torch.exp(-(V + 52.6) / 4.6))
        am = 0.182 * 6.0 * exprel(-(V + 38.0) / 6.0)
        bm = 0.124 * 6.0 * exprel((V + 38.0) / 6.0)
        tau_m = (6.0 / (am + bm).clamp(min=1e-6) / QT).clamp(min=0.02)

        h_inf = 1.0 / (1.0 + torch.exp((V + 48.8) / 10.0))
        ah = 2.88e-6 * 4.63 * exprel((V + 17.0) / 4.63)
        bh = 6.94e-6 * 2.63 * exprel(-(V + 64.4) / 2.63)
        tau_h = (1.0 / (ah + bh).clamp(min=1e-12) / QT).clamp(min=1.0)
        return m_inf, tau_m, h_inf, tau_h

    @staticmethod
    def skv3_gates(V):
        m_inf = 1.0 / (1.0 + torch.exp((V - 18.7) / (-9.7)))
        tau_m = (4.0 / (1.0 + torch.exp((V + 46.56) / (-44.14)))).clamp(min=0.1) / QT
        return m_inf, tau_m

    @staticmethod
    def k_pst_gates(V):
        m_inf = 1.0 / (1.0 + torch.exp(-(V + 1.0) / 12.0))
        tau_m = (1.25 + 175.03 * torch.exp(-(V + 10.0) ** 2 / 400.0)) / QT
        h_inf = 1.0 / (1.0 + torch.exp((V + 54.0) / 11.0))
        tau_h = ((360.0 + (1010.0 + 24.0 * (V + 55.0)) *
                  torch.exp(-((V + 75.0) / 48.0) ** 2)) / QT).clamp(min=0.5)
        return m_inf, tau_m, h_inf, tau_h

    @staticmethod
    def k_tst_gates(V):
        m_inf = 1.0 / (1.0 + torch.exp(-(V + 10.0) / 19.0))
        tau_m = ((0.34 + 0.92 * torch.exp(-((V + 81.0) / 59.0) ** 2)) / QT).clamp(min=0.1)
        h_inf = 1.0 / (1.0 + torch.exp((V + 76.0) / 10.0))
        tau_h = (8.0 + 49.0 * torch.exp(-((V + 73.0) / 23.0) ** 2)) / QT
        return m_inf, tau_m, h_inf, tau_h

    @staticmethod
    def im_gates(V):
        m_inf = 1.0 / (1.0 + torch.exp(-(V + 35.0) / 10.0))
        tau_m = ((1000.0 / (3.3 * (torch.exp((V + 35.0) / 40.0) +
                                     torch.exp(-(V + 35.0) / 20.0)))) / QT).clamp(min=0.5)
        return m_inf, tau_m

    @staticmethod
    def kv21_gates(V):
        m_inf = 1.0 / (1.0 + torch.exp(-(V - 10.0) / 17.0))
        tau_m = (5.0 + 40.0 / (1.0 + torch.exp((V + 40.0) / 15.0))) / QT
        return m_inf, tau_m

    @staticmethod
    def ca_hva_gates(V):
        m_inf = 1.0 / (1.0 + torch.exp(-(V + 27.0) / 3.6))
        cosh_v = torch.exp((V + 30.0) / 5.0) + torch.exp(-(V + 30.0) / 5.0)
        tau_m = (0.5 + 1.0 / cosh_v) / QT
        h_inf = 1.0 / (1.0 + torch.exp((V + 32.0) / 5.18))
        tau_h = (20.0 + 50.0 / cosh_v) / QT
        return m_inf, tau_m, h_inf, tau_h

    @staticmethod
    def ca_lva_gates(V):
        m_inf = 1.0 / (1.0 + torch.exp(-(V + 40.0) / 6.0))
        tau_m = (5.0 + 20.0 / (1.0 + torch.exp((V + 35.0) / 5.0))) / QT
        h_inf = 1.0 / (1.0 + torch.exp((V + 90.0) / 6.4))
        tau_h = (20.0 + 50.0 / (1.0 + torch.exp((V + 50.0) / 7.0))) / QT
        return m_inf, tau_m, h_inf, tau_h

    @staticmethod
    def ih_gates(V):
        m_inf = 1.0 / (1.0 + torch.exp((V + 154.9) / 11.9))
        tau_m = (0.76 + 11.4 / (torch.exp((V + 14.4) / 14.2) +
                                  torch.exp(-(V + 75.5) / 28.0))) * 1000.0 / QT
        return m_inf, tau_m

    @staticmethod
    def sk_gates(ca):
        # BBP SK_E2.mod — Hill equation for Ca binding, tau≈6ms (Kohler et al. 1996)
        ca_um = ca * 1e3
        m_inf = ca_um ** 2 / (ca_um ** 2 + 0.35 ** 2)
        tau_m = torch.full_like(ca, 6.0)
        return m_inf, tau_m

    @staticmethod
    def bk_gates(V, ca):
        ca_um = ca * 1e3
        v_half = -20.0 - 10.0 * torch.log10(ca_um.clamp(min=1e-6))
        m_inf = 1.0 / (1.0 + torch.exp(-(V - v_half) / 15.0))
        tau_m = (1.0 / (torch.exp((V + 40.0) / 30.0) +
                         torch.exp(-(V + 40.0) / 30.0))).clamp(min=0.1) / QT
        return m_inf, tau_m

    @staticmethod
    def kir21_gates(V):
        """Kir2.1 inward rectifier K+ channel (Ishihara & Bhatt 1996).
        Active at hyperpolarized potentials (down state), deactivates upon depolarization.
        Critical for MSN up/down state bistability."""
        m_inf = 1.0 / (1.0 + torch.exp((V + 70.0) / 13.0))
        tau_m = (10.0 / (1.0 + torch.exp((V + 60.0) / 10.0))).clamp(min=0.5, max=50.0)
        return m_inf, tau_m

    @staticmethod
    def girk_gates(V):
        """GIRK (Kir3.1/3.2) — GABA_B-activated inward rectifier K+.
        Conductance is modulated by GABA_B G-protein cascade (handled externally).
        Voltage-dependence from Luscher & Slesinger 2010."""
        m_inf = 1.0 / (1.0 + torch.exp((V + 80.0) / 12.0))
        tau_m = torch.full_like(V, 5.0)  # fast gating, ~5ms
        return m_inf, tau_m

    @staticmethod
    def kv1_gates(V):
        """Kv1.1/1.2 axonal delayed rectifier K+ (Bhatt & Bhatt 2008).
        Important for AP initiation threshold at AIS."""
        m_inf = 1.0 / (1.0 + torch.exp(-(V + 30.0) / 10.0))
        tau_m = (5.0 / (torch.exp((V + 30.0) / 20.0) + torch.exp(-(V + 30.0) / 20.0))).clamp(min=0.2) / QT
        h_inf = 1.0 / (1.0 + torch.exp((V + 50.0) / 5.0))
        tau_h = (50.0 / (torch.exp((V + 50.0) / 15.0) + torch.exp(-(V + 50.0) / 15.0))).clamp(min=1.0) / QT
        return m_inf, tau_m, h_inf, tau_h

    @staticmethod
    def kv4d_gates(V):
        """Kv4.2 dendritic A-type K+ (Migliore et al. 1999).
        Distinct from somatic K_Tst — slower inactivation, different V½."""
        m_inf = 1.0 / (1.0 + torch.exp(-(V + 27.0) / 16.0))
        tau_m = (1.0 + 10.0 / (torch.exp((V + 40.0) / 15.0) + torch.exp(-(V + 40.0) / 15.0))).clamp(min=0.2) / QT
        return m_inf, tau_m


# ──────────────────────────────────────────────────────────────────────────────
# Hines solver (batched on GPU by tree depth levels)
# Pre-computes all index arrays at init time for zero-overhead solve.
# ──────────────────────────────────────────────────────────────────────────────
class HinesSolverGPU:
    def __init__(self, parent_indices: torch.Tensor, n_neurons: int, device: torch.device):
        self.device = device
        self.n_comp = len(parent_indices)
        self.n_neurons = n_neurons
        self.parent = parent_indices.to(device)

        children = [[] for _ in range(self.n_comp)]
        for i in range(self.n_comp):
            p = parent_indices[i].item()
            if p >= 0:
                children[p].append(i)

        depth = [0] * self.n_comp
        root = next(i for i in range(self.n_comp) if parent_indices[i].item() < 0)
        queue = [root]
        visited = set()
        while queue:
            node = queue.pop(0)
            if node in visited:
                continue
            visited.add(node)
            for c in children[node]:
                depth[c] = depth[node] + 1
                queue.append(c)

        max_depth = max(depth) if depth else 0

        # Pre-compute forward elimination pairs (child_nodes, parent_nodes) per level
        # Deepest first, only levels with valid parents
        self.fwd_pairs = []  # list of (child_indices, parent_indices) tensors
        for d in range(max_depth, -1, -1):
            nodes = [i for i in range(self.n_comp) if depth[i] == d]
            child_list = []
            parent_list = []
            for n in nodes:
                p = parent_indices[n].item()
                if p >= 0:
                    child_list.append(n)
                    parent_list.append(p)
            if child_list:
                ci = torch.tensor(child_list, dtype=torch.long, device=device)
                pi = torch.tensor(parent_list, dtype=torch.long, device=device)
                # Pre-expand for scatter
                pi_exp = pi.unsqueeze(0).expand(n_neurons, -1)
                self.fwd_pairs.append((ci, pi, pi_exp))

        # Pre-compute back-substitution levels
        # Root first: (root_nodes, child_nodes_with_parents, their_parents)
        self.back_levels = []
        for d in range(max_depth + 1):
            nodes = [i for i in range(self.n_comp) if depth[i] == d]
            roots = []
            childs = []
            pars = []
            for n in nodes:
                p = parent_indices[n].item()
                if p < 0:
                    roots.append(n)
                else:
                    childs.append(n)
                    pars.append(p)
            ri = torch.tensor(roots, dtype=torch.long, device=device) if roots else None
            ci = torch.tensor(childs, dtype=torch.long, device=device) if childs else None
            pi = torch.tensor(pars, dtype=torch.long, device=device) if pars else None
            self.back_levels.append((ri, ci, pi))

        # Pre-compute the axial coupling contribution to parent diagonals.
        # For each child with a parent, the parent diagonal gets +g_axial[child].
        # We store (all_child_indices, all_parent_indices) for one scatter_add call.
        all_children = []
        all_parents = []
        for i in range(self.n_comp):
            p = parent_indices[i].item()
            if p >= 0:
                all_children.append(i)
                all_parents.append(p)
        if all_children:
            self.axial_child_idx = torch.tensor(all_children, dtype=torch.long, device=device)
            self.axial_parent_idx = torch.tensor(all_parents, dtype=torch.long, device=device)
            self.axial_parent_exp = self.axial_parent_idx.unsqueeze(0).expand(n_neurons, -1)
        else:
            self.axial_child_idx = None
            self.axial_parent_idx = None
            self.axial_parent_exp = None

    def add_axial_to_diag(self, diag: torch.Tensor, g_axial: torch.Tensor):
        """Add children's axial coupling to parent diagonal entries. Single scatter_add."""
        if self.axial_child_idx is not None:
            diag.scatter_add_(1, self.axial_parent_exp, g_axial[:, self.axial_child_idx])

    def solve(self, diag: torch.Tensor, rhs: torch.Tensor,
              coupling: torch.Tensor) -> torch.Tensor:
        d = diag.clone()
        r = rhs.clone()
        # Forward elimination (GPU scatter_add per level)
        for ci, pi, pi_exp in self.fwd_pairs:
            c_i = coupling[:, ci] / d[:, ci].clamp(min=1e-12)
            d.scatter_add_(1, pi_exp, -(c_i * coupling[:, ci]))
            r.scatter_add_(1, pi_exp, c_i * r[:, ci])
        # Back-substitution
        V = torch.zeros_like(rhs)
        for ri, ci, pi in self.back_levels:
            if ri is not None and len(ri) > 0:
                V[:, ri] = r[:, ri] / d[:, ri].clamp(min=1e-12)
            if ci is not None and len(ci) > 0:
                V[:, ci] = (r[:, ci] + coupling[:, ci] * V[:, pi]) / d[:, ci].clamp(min=1e-12)
        return V


# ──────────────────────────────────────────────────────────────────────────────
# Neuron group (batch of neurons with same morphology)
# ──────────────────────────────────────────────────────────────────────────────
class NeuronGroup:
    def __init__(self, name: str, n_neurons: int, compartments: list,
                 cell_type: str, device: torch.device,
                 cell_type_groups: List[Tuple[str, int]] = None):
        """
        If cell_type_groups is provided, this is a heterogeneous batch:
        all neurons share the same tree topology but get per-neuron channel
        densities, scaled areas, and resting potentials from their cell type.
        cell_type_groups: [(cell_type_str, n_neurons), ...]
        """
        self.name = name
        self.cell_type = cell_type  # primary cell type (or first in group)
        self.n_neurons = n_neurons
        self.n_comp = len(compartments)
        self.device = device

        parents = torch.tensor([c['parent'] for c in compartments], dtype=torch.long)
        self.parent_indices = parents
        self.solver = HinesSolverGPU(parents, n_neurons, device)

        diams = torch.tensor([c['diam'] for c in compartments], dtype=torch.float32, device=device)
        lengths = torch.tensor([c['length'] for c in compartments], dtype=torch.float32, device=device)
        base_areas = torch.tensor([c['area'] for c in compartments], dtype=torch.float32, device=device)
        types = torch.tensor([c['type'] for c in compartments], dtype=torch.long, device=device)
        self.diams = diams
        self.areas = base_areas
        swc_total_area = base_areas.sum().item()

        # Base axial coupling from SWC geometry
        g_axial_base = torch.zeros(self.n_comp, device=device)
        for i in range(self.n_comp):
            p = parents[i].item()
            if p >= 0:
                d_child = diams[i].item() * 1e-4
                d_parent = diams[p].item() * 1e-4
                l_child = lengths[i].item() * 1e-4
                l_parent = lengths[p].item() * 1e-4
                r_child = RA * (l_child / 2.0) / (math.pi * (d_child / 2.0) ** 2) if d_child > 0 else 1e12
                r_parent = RA * (l_parent / 2.0) / (math.pi * (d_parent / 2.0) ** 2) if d_parent > 0 else 1e12
                g_axial_base[i] = 1.0 / (r_child + r_parent + 1e-12)
        g_axial_base *= 1e3  # Convert S -> mS

        # ── Per-neuron properties for heterogeneous batches ──
        groups = cell_type_groups if cell_type_groups else [(cell_type, n_neurons)]

        # Allocate per-neuron tensors
        per_areas = torch.zeros(n_neurons, self.n_comp, device=device)
        self.g_channels = torch.zeros(n_neurons, self.n_comp, N_CHANNELS, device=device)
        self.e_pas = torch.zeros(n_neurons, self.n_comp, device=device)
        self.cap = torch.zeros(n_neurons, self.n_comp, device=device)
        self.g_axial = torch.zeros(n_neurons, self.n_comp, device=device)
        self.V = torch.zeros(n_neurons, self.n_comp, device=device)

        offset = 0
        for ct, count in groups:
            config = CELL_TYPES[ct]
            s, e = offset, offset + count

            # Compute target total area from cell type's real morphology
            if config.morph_type == 'swc':
                area_scale = 1.0  # SWC cells use native areas
            else:
                target_comps = build_cell_compartments(config)
                target_area = sum(c['area'] for c in target_comps)
                area_scale = target_area / swc_total_area

            # Scale areas for this neuron range
            scaled = base_areas * area_scale
            per_areas[s:e] = scaled.unsqueeze(0)

            # Axial coupling scaled proportionally (smaller cells = tighter coupling)
            coupling_scale = math.sqrt(area_scale) if area_scale < 1.0 else area_scale ** 0.3
            self.g_axial[s:e] = (g_axial_base * coupling_scale).unsqueeze(0)

            # Per-compartment CM
            cm_soma = config.cm
            cm_dend = config.cm_dend
            cm_vec = torch.full((self.n_comp,), cm_soma, device=device)
            if cm_dend != cm_soma:
                dend_mask = (types == SWC_APICAL) | (types == SWC_BASAL)
                cm_vec[dend_mask] = cm_dend
            self.cap[s:e] = (cm_vec * scaled).unsqueeze(0)

            # Channel densities from cell type config
            dens_map = {
                SWC_SOMA: config.soma_dens, SWC_AXON: config.axon_dens,
                SWC_APICAL: config.apical_dens, SWC_BASAL: config.basal_dens,
            }
            g_dens = torch.zeros(self.n_comp, N_CHANNELS, device=device)
            for i in range(self.n_comp):
                t = types[i].item()
                g_dens[i] = torch.tensor(dens_map.get(t, config.soma_dens), device=device)

            # CA1 Ih gradient: soma→distal apical ~16x (Magee 1998)
            if ct == 'ca1_pyr':
                apical_mask = (types == SWC_APICAL)
                if apical_mask.any():
                    apical_indices = torch.where(apical_mask)[0]
                    fracs = torch.linspace(0, 1, len(apical_indices), device=device)
                    g_dens[apical_indices, 12] *= (1.0 + 15.0 * fracs)

            # g_channels = density (mS/cm2) * area (cm2) = mS
            self.g_channels[s:e] = (g_dens.unsqueeze(0) * scaled.unsqueeze(0).unsqueeze(-1))

            # Resting potential and initial V
            self.e_pas[s:e] = config.e_pas
            self.V[s:e] = config.e_pas

            offset += count

        # Pre-compute axial diagonal (per-neuron)
        self.axial_diag = self.g_axial.clone()
        for i in range(self.n_comp):
            p = parents[i].item()
            if p >= 0:
                self.axial_diag[:, p] += self.g_axial[:, i]

        self.c_over_dt = self.cap / DT

        # Volume factor for Ca dynamics (per-neuron)
        depth_shell = 0.1e-4  # cm
        self.vol_factor = 1.0 / (2.0 * 96485.0 * depth_shell * per_areas.clamp(min=1e-20) * 1e3)

        # Remaining state variables
        self.gates = torch.zeros(n_neurons, self.n_comp, N_GATES, device=device)
        self.ca = torch.full((n_neurons, self.n_comp, 2), CA_REST, device=device)
        # I_ext: per-step transient current (gap junctions, neuromodulation). Zeroed each step.
        # I_stim: persistent injected current (pattern stimulus, recall cue). Caller manages lifetime.
        self.I_ext = torch.zeros(n_neurons, self.n_comp, device=device)
        self.I_stim = torch.zeros(n_neurons, self.n_comp, device=device)
        self.g_ampa = torch.zeros(n_neurons, self.n_comp, device=device)
        self.g_nmda = torch.zeros(n_neurons, self.n_comp, device=device)
        self.g_gaba = torch.zeros(n_neurons, self.n_comp, device=device)
        self.g_gaba_b = torch.zeros(n_neurons, self.n_comp, device=device)  # GABA_B slow inhibition
        self.mglur = torch.zeros(n_neurons, self.n_comp, device=device)    # mGluR1/5 activation (IP3→Ca from ER)
        self.spike_flags = torch.zeros(n_neurons, dtype=torch.bool, device=device)
        self.last_spike_time = torch.full((n_neurons,), -1000.0, device=device)
        self.V_prev_soma = self.V[:, 0].clone()  # match per-neuron resting potential
        self.spike_count = torch.zeros(n_neurons, dtype=torch.long, device=device)
        # Per-step STDP traces (fast for LTP ~20ms, slow for LTD ~35ms)
        # Decay per step, incremented on spike. Used by STDPLearner.update_step().
        self.stdp_trace_plus = torch.zeros(n_neurons, device=device)
        self.stdp_trace_minus = torch.zeros(n_neurons, device=device)
        # Accumulated spike flags over the STDP update window (OR'd each step,
        # cleared by STDPLearner after reading). Separates per-step dynamics
        # from coarser STDP integration cadence without missing spikes.
        self.spike_flags_accum = torch.zeros(n_neurons, dtype=torch.bool, device=device)

        self._init_gates()

    def _init_gates(self):
        V = self.V
        with torch.no_grad():
            m, _, h, _ = ChannelKinetics.nats_gates(V)
            self.gates[:,:,G_m_NaTs] = m; self.gates[:,:,G_h_NaTs] = h
            m, _, h, _ = ChannelKinetics.nap_gates(V)
            self.gates[:,:,G_m_Nap] = m; self.gates[:,:,G_h_Nap] = h
            m, _ = ChannelKinetics.skv3_gates(V); self.gates[:,:,G_m_SKv3] = m
            m, _, h, _ = ChannelKinetics.k_pst_gates(V)
            self.gates[:,:,G_m_KPst] = m; self.gates[:,:,G_h_KPst] = h
            m, _, h, _ = ChannelKinetics.k_tst_gates(V)
            self.gates[:,:,G_m_KTst] = m; self.gates[:,:,G_h_KTst] = h
            m, _ = ChannelKinetics.sk_gates(self.ca[:,:,0]); self.gates[:,:,G_m_SK] = m
            m, _ = ChannelKinetics.im_gates(V); self.gates[:,:,G_m_Im] = m
            m, _ = ChannelKinetics.kv21_gates(V); self.gates[:,:,G_m_Kv21] = m
            m, _ = ChannelKinetics.bk_gates(V, self.ca[:,:,0]); self.gates[:,:,G_m_BK] = m
            m, _, h, _ = ChannelKinetics.ca_hva_gates(V)
            self.gates[:,:,G_m_CaHVA] = m; self.gates[:,:,G_h_CaHVA] = h
            m, _, h, _ = ChannelKinetics.ca_lva_gates(V)
            self.gates[:,:,G_m_CaLVA] = m; self.gates[:,:,G_h_CaLVA] = h
            m, _ = ChannelKinetics.ih_gates(V); self.gates[:,:,G_m_Ih] = m
            m, _ = ChannelKinetics.kir21_gates(V); self.gates[:,:,G_m_Kir] = m
            m, _ = ChannelKinetics.girk_gates(V); self.gates[:,:,G_m_GIRK] = m
            m, _, h, _ = ChannelKinetics.kv1_gates(V)
            self.gates[:,:,G_m_Kv1] = m; self.gates[:,:,G_h_Kv1] = h
            m, _ = ChannelKinetics.kv4d_gates(V); self.gates[:,:,G_m_Kv4d] = m

    @torch.no_grad()
    def step(self, t: float, dt: float):
        # self.c_over_dt is precomputed with DT at construction time.
        # Passing a different dt here would silently violate the integration assumption.
        assert dt == DT, f"step() expects dt={DT} (matches c_over_dt precomputation); got {dt}"
        V = self.V
        gates = self.gates
        ca = self.ca
        g = self.g_channels
        m = gates

        # ── Update gates (exponential Euler) ──
        def _update_1(idx, m_inf, tau_m):
            gates[:,:,idx] = m_inf + (gates[:,:,idx] - m_inf) * torch.exp(-dt / tau_m.clamp(min=0.001))

        def _update_2(idx_m, idx_h, m_inf, tau_m, h_inf, tau_h):
            gates[:,:,idx_m] = m_inf + (gates[:,:,idx_m] - m_inf) * torch.exp(-dt / tau_m.clamp(min=0.001))
            gates[:,:,idx_h] = h_inf + (gates[:,:,idx_h] - h_inf) * torch.exp(-dt / tau_h.clamp(min=0.001))

        _update_2(G_m_NaTs, G_h_NaTs, *ChannelKinetics.nats_gates(V))
        _update_2(G_m_Nap, G_h_Nap, *ChannelKinetics.nap_gates(V))
        _update_1(G_m_SKv3, *ChannelKinetics.skv3_gates(V))
        _update_2(G_m_KPst, G_h_KPst, *ChannelKinetics.k_pst_gates(V))
        _update_2(G_m_KTst, G_h_KTst, *ChannelKinetics.k_tst_gates(V))
        _update_1(G_m_SK, *ChannelKinetics.sk_gates(ca[:,:,0]))
        _update_1(G_m_Im, *ChannelKinetics.im_gates(V))
        _update_1(G_m_Kv21, *ChannelKinetics.kv21_gates(V))
        _update_1(G_m_BK, *ChannelKinetics.bk_gates(V, ca[:,:,0]))
        _update_2(G_m_CaHVA, G_h_CaHVA, *ChannelKinetics.ca_hva_gates(V))
        _update_2(G_m_CaLVA, G_h_CaLVA, *ChannelKinetics.ca_lva_gates(V))
        _update_1(G_m_Ih, *ChannelKinetics.ih_gates(V))
        _update_1(G_m_Kir, *ChannelKinetics.kir21_gates(V))
        _update_1(G_m_GIRK, *ChannelKinetics.girk_gates(V))
        _update_2(G_m_Kv1, G_h_Kv1, *ChannelKinetics.kv1_gates(V))
        _update_1(G_m_Kv4d, *ChannelKinetics.kv4d_gates(V))

        # ── Compute ionic conductances ──
        m_na = m[:,:,G_m_NaTs] ** 3 * m[:,:,G_h_NaTs]
        g_na = (g[:,:,0] + g[:,:,1]) * m_na + g[:,:,2] * m[:,:,G_m_Nap] * m[:,:,G_h_Nap]

        g_k = (g[:,:,3] * m[:,:,G_m_SKv3] +
               g[:,:,4] * m[:,:,G_m_KPst] ** 2 * m[:,:,G_h_KPst] +
               g[:,:,5] * m[:,:,G_m_KTst] ** 4 * m[:,:,G_h_KTst] +
               g[:,:,6] * m[:,:,G_m_SK] +
               g[:,:,7] * m[:,:,G_m_Im] +
               g[:,:,8] * m[:,:,G_m_Kv21] +
               g[:,:,9] * m[:,:,G_m_BK] +
               g[:,:,14] * m[:,:,G_m_Kir] +    # Kir2.1 inward rectifier
               g[:,:,16] * m[:,:,G_m_Kv1] * m[:,:,G_h_Kv1] +  # Kv1 axonal
               g[:,:,17] * m[:,:,G_m_Kv4d])   # Kv4 dendritic A-type
        # NOTE: GIRK (col 15) is NOT included in g_k — it is handled separately below
        # as g_k_girk so GABA_B G-protein activation can scale only the GIRK channel.

        g_ca = (g[:,:,10] * m[:,:,G_m_CaHVA] ** 2 * m[:,:,G_h_CaHVA] +
                g[:,:,11] * m[:,:,G_m_CaLVA] ** 2 * m[:,:,G_h_CaLVA])

        g_ih = g[:,:,12] * m[:,:,G_m_Ih]
        g_pas = g[:,:,13]

        mg_block = 1.0 / (1.0 + torch.exp(-0.062 * V) / 3.57)
        g_nmda_eff = self.g_nmda * mg_block

        # GABA_B activates GIRK via G-protein cascade — modulate GIRK conductance.
        # GABA_B receptors do NOT conduct K+ directly; they open GIRK via Gβγ.
        # So GIRK is the single K+ channel, its conductance scaled by GABA_B activation.
        # g_k (line above) does NOT include column 15 — GIRK is handled here only.
        # Baseline 1.0 (full intrinsic open at rest) + up to 5x additional via GABA_B
        # G-protein cascade (Luscher & Slesinger 2010). Cell-type GIRK densities are
        # small in pyramidals (0.2-0.5 mS/cm²) so baseline is moderate.
        girk_activation = 1.0 + 5.0 * self.g_gaba_b / (self.g_gaba_b + 0.001)
        g_k_girk = g[:,:,15] * m[:,:,G_m_GIRK] * girk_activation

        g_total = (g_na + g_k + g_ca + g_ih + g_pas + g_k_girk +
                   self.g_ampa + g_nmda_eff + self.g_gaba)
        I_rev = (g_na * E_NA + g_k * E_K + g_ca * E_CA + g_ih * E_H + g_pas * self.e_pas +
                 g_k_girk * E_K +   # GIRK reverses at E_K (carries the GABA_B effect)
                 self.g_gaba * (-80.0))

        # ── Build Hines system ──
        diag = self.c_over_dt + g_total + self.axial_diag
        rhs = self.c_over_dt * V + self.I_ext + self.I_stim + I_rev

        V_new = self.solver.solve(diag, rhs, self.g_axial).clamp(-100.0, 60.0)

        # ── Update calcium ──
        i_ca = g_ca * (V_new - E_CA)
        # mGluR1/5 → IP3 → Ca release from ER (Bhatt et al. 2009, Bhatt & bhatt 2005)
        mglur_ca = self.mglur * 0.005  # mGluR activation → Ca²⁺ release rate
        dca_0 = (-0.05 * i_ca * self.vol_factor - (ca[:,:,0] - CA_REST) / 50.0 + mglur_ca) * dt
        ca[:,:,0] = (ca[:,:,0] + dca_0).clamp(1e-8, 0.01)
        dca_1 = ((ca[:,:,0] - ca[:,:,1]) / 500.0) * dt
        ca[:,:,1] = (ca[:,:,1] + dca_1).clamp(1e-8, 0.01)

        # ── Spike detection ──
        V_soma = V_new[:, 0]
        crossing = (self.V_prev_soma < SPIKE_THRESH) & (V_soma >= SPIKE_THRESH)
        self.spike_flags.copy_(crossing)  # in-place to preserve views
        self.last_spike_time[crossing] = t
        self.spike_count += crossing.long()
        self.V_prev_soma.copy_(V_soma)    # in-place

        # ── Decay synaptic conductances ──
        self.g_ampa *= DECAY_AMPA
        self.g_nmda *= DECAY_NMDA
        self.g_gaba *= DECAY_GABA
        self.g_gaba_b *= DECAY_GABA_B
        self.mglur *= DECAY_MGLUR

        # ── Update STDP spike traces (exponential, per-step) ──
        # Fast trace (τ ~16.8ms for LTP), slow trace (τ ~33.7ms for LTD)
        self.stdp_trace_plus *= math.exp(-dt / 16.8)
        self.stdp_trace_minus *= math.exp(-dt / 33.7)
        self.stdp_trace_plus[crossing] += 1.0
        self.stdp_trace_minus[crossing] += 1.0
        # Accumulate spike flags across the STDP update window so coarser STDP
        # cadence (every N steps) still sees every spike within that window.
        self.spike_flags_accum |= crossing

        self.V.copy_(V_new)               # in-place to preserve views

        # ── Clear per-step transient current (gap junctions / neuromod) ──
        # I_stim (persistent stimulus) is NOT cleared here — caller manages it.
        self.I_ext.zero_()


class NeuronGroupView:
    """A view into a slice of a NeuronGroup, sharing the same underlying tensors.
    Used so that connections can target sub-populations while step() processes all at once."""

    def __init__(self, parent: NeuronGroup, start: int, count: int, name: str):
        self.parent = parent
        self.name = name
        self.cell_type = parent.cell_type
        self.start = start
        self.n_neurons = count
        self.n_comp = parent.n_comp
        self.device = parent.device
        s, e = start, start + count
        # Create views (not copies) into parent tensors
        self.V = parent.V[s:e]
        self.gates = parent.gates[s:e]
        self.ca = parent.ca[s:e]
        self.I_ext = parent.I_ext[s:e]
        self.I_stim = parent.I_stim[s:e]
        self.g_ampa = parent.g_ampa[s:e]
        self.g_nmda = parent.g_nmda[s:e]
        self.g_gaba = parent.g_gaba[s:e]
        self.g_gaba_b = parent.g_gaba_b[s:e]
        self.mglur = parent.mglur[s:e]
        self.spike_flags = parent.spike_flags[s:e]
        self.last_spike_time = parent.last_spike_time[s:e]
        self.spike_count = parent.spike_count[s:e]
        self.V_prev_soma = parent.V_prev_soma[s:e]
        self.stdp_trace_plus = parent.stdp_trace_plus[s:e]
        self.stdp_trace_minus = parent.stdp_trace_minus[s:e]
        self.spike_flags_accum = parent.spike_flags_accum[s:e]

    def step(self, t, dt):
        pass  # Handled by parent


# ──────────────────────────────────────────────────────────────────────────────
# Synaptic connections (sparse)
# ──────────────────────────────────────────────────────────────────────────────
# ──────────────────────────────────────────────────────────────────────────────
# White matter tracts — real anatomical distances and myelinated conduction
# Distances in mm from human DTI tractography (Jbabdi et al. 2015, Catani 2012)
# Conduction velocity: myelinated 3-80 m/s depending on fiber diameter
# ──────────────────────────────────────────────────────────────────────────────
# Region 3D coordinates (mm, approximate MNI space centroids, scaled to model)
REGION_COORDS = {
    'pfc': (0.0, 40.0, 20.0),       # prefrontal cortex
    'sens': (0.0, -30.0, 40.0),     # sensory/parietal cortex
    'ec': (25.0, -10.0, -20.0),     # entorhinal cortex (medial temporal)
    'hipp': (25.0, -20.0, -10.0),   # hippocampus
    'thal': (0.0, -10.0, 5.0),      # thalamus (central)
    'bg': (15.0, 5.0, 5.0),         # basal ganglia (striatum/pallidum)
    'amyg': (22.0, 0.0, -15.0),     # amygdala (medial temporal)
    'cereb': (0.0, -55.0, -30.0),   # cerebellum (posterior fossa)
}

# Tract-specific conduction velocities (m/s) based on fiber diameter
# Myelinated: v ≈ 6 * diameter_um (Rushton 1951, Waxman & Bennett 1972)
TRACT_VELOCITY = {
    'corticocortical': 10.0,   # thin unmyelinated/thinly myelinated (U-fibers, ~1-2μm)
    'thalamocortical': 25.0,   # medium myelinated (~4μm, internal capsule)
    'corticothalamic': 20.0,   # medium myelinated
    'corticostriatal': 15.0,   # medium, internal capsule
    'striatopallidal': 8.0,    # short, thin
    'pallidothalamic': 12.0,   # ansa lenticularis / fasciculus lenticularis
    'corticopontine': 30.0,    # thick myelinated, cerebral peduncle (~5μm)
    'pontocebellar': 25.0,     # middle cerebellar peduncle
    'cerebellothalamic': 20.0, # superior cerebellar peduncle
    'perforant': 5.0,          # thin, unmyelinated (angular bundle)
    'schaffer': 3.0,           # unmyelinated within hippocampus
    'mossy_fiber': 2.0,        # unmyelinated, short
    'fornix': 15.0,            # myelinated (hippocampus↔subcortical)
    'uncinate': 12.0,          # PFC↔amygdala/temporal
    'hyperdirect': 25.0,       # cortex→STN, fast myelinated
    'local': 1.0,              # within-region unmyelinated (~0.5-1μm)
}

def _region_of(pop_name: str) -> str:
    """Map population name to brain region."""
    if pop_name.startswith('pfc'): return 'pfc'
    if pop_name.startswith('sens'): return 'sens'
    if pop_name.startswith('ec'): return 'ec'
    if pop_name in ('ca3', 'ca3_in', 'ca1', 'ca1_in', 'dg', 'dg_in'): return 'hipp'
    if pop_name.startswith('thal'): return 'thal'
    if pop_name in ('d1_msn', 'd2_msn', 'gpi', 'stn'): return 'bg'
    if pop_name.startswith('amyg'): return 'amyg'
    if pop_name in ('purkinje', 'granule', 'deep_nuc'): return 'cereb'
    return 'pfc'  # default

def compute_tract_delay(pre_name: str, post_name: str, tract_type: str = None) -> Tuple[float, float]:
    """Compute axonal delay from real tract distance and myelinated conduction velocity.
    Returns (mean_delay_ms, jitter_ms)."""
    pre_region = _region_of(pre_name)
    post_region = _region_of(post_name)

    if pre_region == post_region:
        # Within-region: short unmyelinated, ~0.5-2mm
        distance_mm = 1.0
        velocity = TRACT_VELOCITY['local']
    else:
        # Between-region: compute Euclidean distance from region coordinates
        p1 = REGION_COORDS.get(pre_region, (0, 0, 0))
        p2 = REGION_COORDS.get(post_region, (0, 0, 0))
        distance_mm = math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))
        # Select tract velocity
        if tract_type and tract_type in TRACT_VELOCITY:
            velocity = TRACT_VELOCITY[tract_type]
        else:
            velocity = 15.0  # default medium myelinated

    delay_ms = distance_mm / velocity  # distance(mm) / velocity(m/s) = delay(ms)
    jitter_ms = delay_ms * 0.1  # 10% jitter (variation in fiber path/diameter)
    return max(0.5, delay_ms), max(0.05, jitter_ms)


class SynapticConnection:

    def __init__(self, pre_group: NeuronGroup, post_group: NeuronGroup,
                 conn_prob: float, syn_type: str, weight: float, device: torch.device,
                 delay_category: str = 'within', g_scale: float = 1.0,
                 target_location: str = 'proximal'):
        self.pre = pre_group
        self.post = post_group
        self.syn_type = syn_type
        self.g_scale = g_scale  # pathway-specific conductance multiplier
        self.target_location = target_location  # 'proximal', 'distal', or 'soma'
        self.device = device

        n_pre, n_post = pre_group.n_neurons, post_group.n_neurons
        # Topographic connectivity: nearby neurons connect preferentially
        # Each neuron gets a position (0 to 1) within its population
        # Connection probability decays with distance: p * exp(-dist²/2σ²)
        # σ = 0.3 gives ~70% local bias (Levy & Bhatt 2012)
        pre_pos = torch.linspace(0, 1, n_pre, device=device)
        post_pos = torch.linspace(0, 1, n_post, device=device)
        dist_matrix = (pre_pos.unsqueeze(1) - post_pos.unsqueeze(0)).abs()
        topo_sigma = 0.3
        topo_prob = conn_prob * torch.exp(-dist_matrix ** 2 / (2 * topo_sigma ** 2))
        # Normalize so mean probability matches conn_prob
        topo_prob = topo_prob * (conn_prob / topo_prob.mean().clamp(min=1e-6))
        topo_prob = topo_prob.clamp(0, 1)
        conn_mask = torch.rand(n_pre, n_post, device=device) < topo_prob
        pre_idx, post_idx = torch.where(conn_mask)
        self.pre_idx = pre_idx
        self.post_idx = post_idx
        self.n_synapses = len(pre_idx)
        self.weights = torch.full((self.n_synapses,), weight, device=device)
        self.active = torch.ones(self.n_synapses, dtype=torch.bool, device=device)

        if syn_type == 'gaba' and target_location != 'distal':
            self.target_comp = torch.zeros(self.n_synapses, dtype=torch.long, device=device)
        elif target_location == 'distal':
            # SST interneurons target distal dendrites (Urban-Ciecko & Bhatt 2016)
            n_comp = post_group.n_comp
            distal_start = max(1, n_comp * 3 // 5)  # distal 40% of dendrite
            distal_end = n_comp
            if distal_end > distal_start:
                self.target_comp = torch.randint(distal_start, distal_end,
                                                  (self.n_synapses,), device=device)
            else:
                self.target_comp = torch.zeros(self.n_synapses, dtype=torch.long, device=device)
        else:
            # CRITICAL: Cluster synapses from same presynaptic neuron onto same dendritic branch
            # This enables dendritic NMDA spikes (5-10 colocated synapses -> nonlinear amplification)
            n_comp = post_group.n_comp
            parent_indices = post_group.parent_indices if hasattr(post_group, 'parent_indices') else None
            if parent_indices is None and hasattr(post_group, 'parent'):
                parent_indices = post_group.parent.parent_indices
            self.target_comp = torch.zeros(self.n_synapses, dtype=torch.long, device=device)
            if n_comp > 1 and parent_indices is not None:
                # Build children map for dendritic branch traversal
                children_map = {}
                for ci in range(len(parent_indices)):
                    pi = parent_indices[ci].item()
                    if pi >= 0:
                        children_map.setdefault(pi, []).append(ci)
                # Dendritic compartments only (exclude soma=0)
                dend_comps = [i for i in range(1, n_comp)]
                if len(dend_comps) == 0:
                    dend_comps = [0]
                # For each unique (pre, post) pair, pick one branch and cluster synapses
                pair_to_branch = {}
                for syn_i in range(self.n_synapses):
                    pre_n = pre_idx[syn_i].item()
                    post_n = post_idx[syn_i].item()
                    pair_key = (pre_n, post_n)
                    if pair_key not in pair_to_branch:
                        # Deterministic branch choice per (pre,post) pair — reproducible across runs.
                        # Uses a simple hash so seed depends on pair identity, not RNG state.
                        branch_seed = (pre_n * 2654435761 + post_n * 40503) % len(dend_comps)
                        seed_comp = dend_comps[branch_seed]
                        # Collect branch: seed + parent + children (3-5 adjacent compartments)
                        branch = [seed_comp]
                        p = parent_indices[seed_comp].item()
                        if p >= 0 and p != 0:  # add parent (skip soma)
                            branch.append(p)
                        for ch in children_map.get(seed_comp, []):
                            branch.append(ch)
                        # Add grandchildren if branch too small
                        if len(branch) < 3:
                            for ch in children_map.get(seed_comp, []):
                                for gch in children_map.get(ch, []):
                                    branch.append(gch)
                        branch = branch[:5]  # cap at 5 compartments
                        pair_to_branch[pair_key] = branch
                    branch = pair_to_branch[pair_key]
                    # Cycle through branch compartments for this synapse
                    comp_idx = branch[syn_i % len(branch)]
                    self.target_comp[syn_i] = comp_idx
            else:
                # Single-compartment neurons: all synapses go to soma
                pass  # already zeros

        # Axonal delays from real white matter tract physics
        # delay = distance / conduction_velocity + jitter
        pre_name = pre_group.name if hasattr(pre_group, 'name') else ''
        post_name = post_group.name if hasattr(post_group, 'name') else ''
        mean_delay, jitter = compute_tract_delay(pre_name, post_name, delay_category)
        if self.n_synapses > 0:
            self.delays = torch.empty(self.n_synapses, device=device).normal_(mean_delay, jitter).clamp(min=0.5)
            self.delay_steps = (self.delays / DT).round().long().clamp(min=1)
            max_delay = self.delay_steps.max().item()
        else:
            self.delays = torch.zeros(0, device=device)
            self.delay_steps = torch.zeros(0, dtype=torch.long, device=device)
            max_delay = 1

        # Spike queue: circular buffer of size max_delay+1
        # Each slot holds a boolean mask over synapses that should fire at that slot
        self._queue_len = max_delay + 1
        self._spike_queue = torch.zeros(self._queue_len, self.n_synapses,
                                        dtype=torch.bool, device=device)
        self._queue_head = 0  # current timestep slot

        # GABA multiplier hook (for neuromodulation)
        self.gaba_multiplier = 1.0

        # Short-term plasticity (Tsodyks-Markram model)
        # U: baseline release probability, tau_d: depression recovery, tau_f: facilitation decay
        self.stp_u = 0.0   # 0 = no STP
        self.stp_tau_d = 200.0  # ms
        self.stp_tau_f = 50.0   # ms
        if self.n_synapses > 0:
            # State variables: x=available resources (0-1), u=release prob (0-1)
            self.stp_x = torch.ones(self.n_synapses, device=device)
            self.stp_u_state = torch.zeros(self.n_synapses, device=device)
            self.stp_last_spike = torch.full((self.n_synapses,), -1000.0, device=device)

    def set_stp(self, U: float, tau_d: float, tau_f: float):
        """Configure short-term plasticity. U>0.5 = depressing, U<0.3 = facilitating."""
        self.stp_u = U
        self.stp_tau_d = tau_d
        self.stp_tau_f = tau_f

    def enqueue_spikes(self):
        """Check pre-synaptic spikes and schedule them for future delivery."""
        if self.n_synapses == 0:
            return
        pre_spiked = self.pre.spike_flags[self.pre_idx] & self.active
        if not pre_spiked.any():
            return
        active_syn = torch.where(pre_spiked)[0]
        delays = self.delay_steps[active_syn]
        # Compute target slots in circular buffer
        target_slots = (self._queue_head + delays) % self._queue_len
        # Group by unique target slot for efficiency
        unique_slots = target_slots.unique()
        for slot in unique_slots:
            mask = target_slots == slot
            syn_indices = active_syn[mask]
            self._spike_queue[slot.item()].scatter_(0, syn_indices, torch.ones_like(syn_indices, dtype=torch.bool))

    def propagate(self, t: float):
        """Dequeue spikes from the current head slot and deliver them.
        t: current simulation time (ms). Used to reconstruct emit time of delayed spikes."""
        if self.n_synapses == 0:
            return
        # Get synapses that should fire now
        due = self._spike_queue[self._queue_head]
        if not due.any():
            # Advance head
            self._queue_head = (self._queue_head + 1) % self._queue_len
            return

        active = torch.where(due)[0]
        # Clear the slot
        self._spike_queue[self._queue_head].zero_()
        # Advance head
        self._queue_head = (self._queue_head + 1) % self._queue_len

        # Clamp indices to valid range for the post group
        post_neuron = self.post_idx[active].clamp(0, self.post.n_neurons - 1)
        tgt_comp = self.target_comp[active].clamp(0, self.post.n_comp - 1)
        idx = post_neuron * self.post.n_comp + tgt_comp
        max_idx = self.post.n_neurons * self.post.n_comp - 1
        idx = idx.clamp(0, max_idx)
        w = self.weights[active]

        # Apply short-term plasticity (Tsodyks-Markram 1997)
        # Use the EMIT time of the spike being delivered (t - delay), NOT the latest
        # presynaptic spike time — under delays >1 step, pre may have fired again since.
        stp_scale = 1.0
        if self.stp_u > 0 and len(active) > 0:
            emit_time = t - self.delay_steps[active].float() * DT
            dt_since = (emit_time - self.stp_last_spike[active]).clamp(min=0.01)
            # Recovery of available resources
            self.stp_x[active] = 1.0 - (1.0 - self.stp_x[active]) * torch.exp(-dt_since / self.stp_tau_d)
            # Facilitation of release probability
            self.stp_u_state[active] = self.stp_u + (self.stp_u_state[active] - self.stp_u) * torch.exp(-dt_since / self.stp_tau_f)
            # Effective release = u * x
            u_eff = self.stp_u_state[active]
            x_eff = self.stp_x[active]
            # Normalize by U so first pulse (x=1, u recovers to U) gives scale≈1.
            # Cap at 10 to prevent small-U facilitating synapses from overshooting
            # past physiological range (real facilitation maxes ~5-8× first-pulse amplitude).
            stp_scale = (u_eff * x_eff / self.stp_u).clamp(max=10.0)
            # Update state: use resources, increase facilitation
            self.stp_x[active] = x_eff * (1.0 - u_eff)
            self.stp_u_state[active] = u_eff + self.stp_u * (1.0 - u_eff)
            self.stp_last_spike[active] = emit_time
            w = w * stp_scale

        # Per-contact conductances (in mS) scaled by pathway-specific g_scale
        gs = self.g_scale
        if self.syn_type == 'ampa':
            self.post.g_ampa.view(-1).scatter_add_(0, idx, w * 0.75e-3 * gs)
            # mGluR1/5 co-activation: glutamate also activates metabotropic receptors
            # ~10% of ionotropic conductance goes to mGluR → IP3 → ER Ca release
            self.post.mglur.view(-1).scatter_add_(0, idx, w * 0.075e-3 * gs)
        elif self.syn_type == 'nmda':
            self.post.g_nmda.view(-1).scatter_add_(0, idx, w * 1.5e-3 * gs)
            self.post.mglur.view(-1).scatter_add_(0, idx, w * 0.15e-3 * gs)
        elif self.syn_type == 'gaba':
            gaba_w = w * 1.3e-3 * self.gaba_multiplier * gs
            self.post.g_gaba.view(-1).scatter_add_(0, idx, gaba_w)
            # GABA_B co-release: ~20% of GABA_A conductance, slow metabotropic
            gaba_b_w = gaba_w * 0.2
            self.post.g_gaba_b.view(-1).scatter_add_(0, idx, gaba_b_w)


# ──────────────────────────────────────────────────────────────────────────────
# STDP Learner
# ──────────────────────────────────────────────────────────────────────────────
class STDPLearner:
    """Per-step trace-based STDP (all-pair interactions).

    On each step we read the decayed pre/post spike traces on the underlying
    NeuronGroup (see NeuronGroup.stdp_trace_plus/_minus). When a post-synaptic
    cell fires now, every currently-nonzero pre-trace contributes to LTP. When a
    pre-synaptic cell fires now, every currently-nonzero post-trace contributes
    to LTD. This is the standard pair-based model (Gerstner & Kistler 2002,
    Morrison et al. 2008).

    Calcium rule reads local Ca at the synapse's actual target_comp, not soma.
    """

    def __init__(self, connection: SynapticConnection,
                 a_plus=0.005, a_minus=0.00525, tau_plus=16.8, tau_minus=33.7,
                 w_max=5.0, w_min=0.0, rule='standard', tau=None):
        self.conn = connection
        self.a_plus = a_plus
        self.a_minus = a_minus
        self.tau_plus = tau_plus
        self.tau_minus = tau_minus
        self.tau = tau if tau is not None else tau_plus
        self.w_max = w_max
        self.w_min = w_min
        self.rule = rule
        self.eligibility = torch.zeros(connection.n_synapses, device=connection.device)
        # Dopamine scaling applied by Brain.run via set_dopamine before update_step
        self._dopamine = 1.0

    def set_dopamine(self, da: float):
        self._dopamine = da

    def _resize_eligibility(self):
        if self.eligibility.shape[0] != self.conn.weights.shape[0]:
            new_elig = torch.zeros_like(self.conn.weights)
            n = min(self.eligibility.shape[0], new_elig.shape[0])
            new_elig[:n] = self.eligibility[:n]
            self.eligibility = new_elig

    def update_step(self):
        """Per-step STDP update using exponential spike traces on the neuron groups."""
        n_syn = self.conn.n_synapses
        if n_syn == 0:
            return

        pre = self.conn.pre
        post = self.conn.post
        pre_idx = self.conn.pre_idx
        post_idx = self.conn.post_idx

        if self.rule == 'calcium':
            # Graupner & Brunel 2012 — read Ca at the synapse's actual target compartment.
            # Distal dendritic synapses see much higher local Ca than soma during BPAP+NMDA.
            theta_d = CA_REST * 1.05
            theta_p = CA_REST * 1.2
            # post.ca is [n_neurons, n_comp, 2]; index by (post_neuron, target_comp, fast-pool)
            ca_at_syn = post.ca[post_idx, self.conn.target_comp.clamp(0, post.n_comp - 1), 0]
            ltp_mask = ca_at_syn > theta_p
            ltd_mask = (ca_at_syn > theta_d) & (~ltp_mask)
            dw = torch.zeros_like(self.conn.weights)
            # Rates scaled down since this runs per-step, not per-pattern.
            dw[ltp_mask] = self.a_plus * 0.05 * (ca_at_syn[ltp_mask] - theta_p) / theta_p
            dw[ltd_mask] = -self.a_minus * 0.02 * (ca_at_syn[ltd_mask] - theta_d) / theta_d
            self.conn.weights = (self.conn.weights + dw).clamp(self.w_min, self.w_max)
            return

        if self.rule == 'hebbian':
            # Correlational rule: both pre-trace and post-trace nonzero recently → LTP only.
            # Fires at a low per-step rate so behavior is smooth over long training.
            pre_t = pre.stdp_trace_plus[pre_idx]
            post_t = post.stdp_trace_plus[post_idx]
            both = (pre_t > 0.05) & (post_t > 0.05)
            dw = torch.zeros_like(self.conn.weights)
            dw[both] = self.a_plus * 0.1 * pre_t[both] * post_t[both]
            self.conn.weights = (self.conn.weights + dw).clamp(self.w_min, self.w_max)
            return

        # Pair-based trace STDP (standard + dopamine rules).
        # Uses spike_flags_accum (OR across the STDP update window) instead of
        # spike_flags (single step) so no spikes are missed when the STDP
        # update cadence is coarser than the integration step.
        post_spiked_now = post.spike_flags_accum[post_idx].float()
        pre_spiked_now = pre.spike_flags_accum[pre_idx].float()
        if post_spiked_now.sum() == 0 and pre_spiked_now.sum() == 0:
            return

        pre_trace = pre.stdp_trace_plus[pre_idx]
        post_trace = post.stdp_trace_minus[post_idx]
        dw = (self.a_plus * post_spiked_now * pre_trace
              - self.a_minus * pre_spiked_now * post_trace)

        if self.rule == 'standard':
            self.conn.weights = (self.conn.weights + dw).clamp(self.w_min, self.w_max)
        elif self.rule == 'dopamine':
            self._resize_eligibility()
            # Eligibility trace: decays slowly, integrates dw, gated by phasic DA.
            # Decay chosen so trace lifetime ~1s at dt=0.025ms: exp(-dt/1000) per step.
            self.eligibility = self.eligibility * math.exp(-DT / 1000.0) + dw
            self.conn.weights = (self.conn.weights + self._dopamine * self.eligibility * 0.01).clamp(
                self.w_min, self.w_max)


# ──────────────────────────────────────────────────────────────────────────────
# Neuromodulatory Systems
# ──────────────────────────────────────────────────────────────────────────────
class Neuromodulation:
    """Four neuromodulatory systems stored as GPU scalars with exponential decay."""

    def __init__(self, device: torch.device):
        self.device = device
        # Current levels (dimensionless, baseline = 0.0)
        self.dopamine = torch.tensor(0.0, device=device)
        self.serotonin = torch.tensor(0.0, device=device)
        self.norepinephrine = torch.tensor(0.0, device=device)
        self.acetylcholine = torch.tensor(0.0, device=device)
        # Decay factors (pre-computed for DT step)
        self._decay_da = math.exp(-DT / 500.0)
        self._decay_5ht = math.exp(-DT / 1000.0)
        self._decay_ne = math.exp(-DT / 300.0)
        self._decay_ach = math.exp(-DT / 600.0)

    def step(self):
        """Decay all modulators by one DT timestep."""
        self.dopamine *= self._decay_da
        self.serotonin *= self._decay_5ht
        self.norepinephrine *= self._decay_ne
        self.acetylcholine *= self._decay_ach

    def reward_signal(self, magnitude: float = 1.0):
        """Phasic dopamine release in response to reward."""
        self.dopamine += magnitude

    def arousal_signal(self, magnitude: float = 1.0):
        """Increase norepinephrine (arousal/alertness)."""
        self.norepinephrine += magnitude

    def stress_signal(self, magnitude: float = 1.0):
        """Increase serotonin (mood/inhibitory modulation)."""
        self.serotonin += magnitude

    def attention_signal(self, magnitude: float = 1.0):
        """Increase acetylcholine (attention/thalamic gating)."""
        self.acetylcholine += magnitude

    def get_stdp_lr_multiplier(self) -> float:
        """DA modulates STDP A+ in basal ganglia pathways."""
        return 1.0 + self.dopamine.item()

    def get_gaba_multiplier(self) -> torch.Tensor:
        """5-HT modulates inhibitory (GABA) gain."""
        return 1.0 + 0.3 * self.serotonin

    def get_ne_background_boost(self) -> float:
        """NE increases background activity rate."""
        return self.norepinephrine.item() * 0.5e-3  # small current boost in uA

    def get_ne_leak_factor(self) -> torch.Tensor:
        """NE decreases leak conductance (increases excitability)."""
        return 1.0 / (1.0 + 0.2 * self.norepinephrine)

    def get_thalamic_gain(self) -> torch.Tensor:
        """ACh increases thalamic relay transmission."""
        return 1.0 + 0.5 * self.acetylcholine


# ──────────────────────────────────────────────────────────────────────────────
# Astrocyte Model (simplified, one per brain region)
# ──────────────────────────────────────────────────────────────────────────────
class Astrocyte:
    """Simplified astrocyte: tracks [Ca2+], releases gliotransmitter on threshold."""

    def __init__(self, region_name: str, neuron_group, device: torch.device):
        self.region_name = region_name
        self.group = neuron_group  # NeuronGroupView
        self.device = device
        self.calcium = torch.tensor(0.0, device=device)  # uM
        self.tau_ca = 5000.0  # ms
        self._decay_ca = math.exp(-DT / 5000.0)
        self.threshold = 0.5  # uM
        self.gliotransmitter_active = False

    def step(self, dt: float, t: float):
        """Called every 10ms. Check firing rate and update Ca2+."""
        # Estimate average firing rate from spike_count over recent window
        # We use spike_flags as a proxy for instantaneous activity
        n_active = self.group.spike_flags.sum().item()
        n_total = max(1, self.group.n_neurons)
        # Approximate instantaneous rate (spikes per neuron per ms -> Hz)
        inst_rate = (n_active / n_total) * (1000.0 / max(dt, 0.1))

        # Ca2+ dynamics: rises with activity, decays to baseline
        if inst_rate > 20.0:
            ca_drive = (inst_rate - 20.0) * 0.001  # slow rise
        else:
            ca_drive = 0.0
        self.calcium = self.calcium * math.exp(-dt / self.tau_ca) + ca_drive * dt

        # Check threshold for gliotransmitter release
        if self.calcium.item() > self.threshold:
            self.gliotransmitter_active = True
        else:
            self.gliotransmitter_active = False

    def apply_gliotransmitter(self):
        """If active, add small conductances to nearby neurons."""
        if not self.gliotransmitter_active:
            return
        # Glutamate release -> small AMPA potentiation on excitatory neurons
        self.group.g_ampa[:, 0] += 0.01e-3  # 0.01 nS -> mS, small potentiation
        # ATP/adenosine -> small inhibitory conductance (depression)
        self.group.g_gaba[:, 0] += 0.005e-3  # 0.005 nS -> mS


# ──────────────────────────────────────────────────────────────────────────────
# Brain Region spec
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class BrainRegionSpec:
    name: str
    neuron_groups: list
    internal_conn_prob: float = 0.2
    internal_weight: float = 1.0


# ──────────────────────────────────────────────────────────────────────────────
# Brain
# ──────────────────────────────────────────────────────────────────────────────
class Brain:
    def __init__(self, device: str = 'cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"[Brain] Using device: {self.device}")
        if self.device.type == 'cuda':
            print(f"[Brain] GPU: {torch.cuda.get_device_name(0)}")
            print(f"[Brain] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

        self.neuron_groups: Dict[str, NeuronGroup] = {}
        self.connections: List[SynapticConnection] = []
        self.stdp_learners: List[STDPLearner] = []
        self.t = 0.0
        self.step_count = 0
        self._swc_cache = {}  # cache: swc_file -> compartments

    def _get_swc_compartments(self, config: CellTypeConfig) -> list:
        """Load real reconstructed morphology from SWC file, with d-lambda compartmentalization."""
        swc_file = config.swc_file
        target_ncomp = config.n_comp
        cache_key = (swc_file, target_ncomp)
        if cache_key in self._swc_cache:
            return self._swc_cache[cache_key]

        base_dir = os.path.dirname(os.path.abspath(__file__))
        if swc_file and swc_file != 'hay2011_swc.js':
            filepath = os.path.join(base_dir, swc_file)
            if os.path.exists(filepath):
                print(f"[Brain] Parsing SWC morphology from {swc_file}...")
                swc_data = parse_swc_standard(filepath)
                print(f"[Brain] Parsed {len(swc_data)} SWC points")
                comps = build_compartments_from_swc(swc_data, target_ncomp)
                print(f"[Brain] Built {len(comps)} compartments from {swc_file}")
                self._swc_cache[cache_key] = comps
                return comps
            else:
                print(f"[Brain] WARNING: {swc_file} not found, using algorithmic morphology")

        # Fallback: Hay 2011 JS format (cortical L5b) or algorithmic
        if not swc_file or swc_file == 'hay2011_swc.js':
            hay_key = ('hay2011', target_ncomp)
            if hay_key not in self._swc_cache:
                print("[Brain] Parsing SWC morphology from hay2011_swc.js...")
                swc_data = parse_swc_js(os.path.join(base_dir, 'hay2011_swc.js'))
                print(f"[Brain] Parsed {len(swc_data)} SWC points")
                comps = build_compartments_from_swc(swc_data, target_ncomp)
                print(f"[Brain] Built {len(comps)} compartments from morphology")
                self._swc_cache[hay_key] = comps
            return self._swc_cache[hay_key]

        # Algorithmic fallback
        comps = build_cell_compartments(config)
        self._swc_cache[cache_key] = comps
        return comps

    def build(self):
        print("\n" + "=" * 70)
        print("BUILDING MINIATURE BRAIN")
        print("=" * 70)
        t_start = time.time()

        # Define all sub-populations: (name, n_neurons, cell_type)
        # Each cell type has biophysically accurate channel densities and morphology
        sub_pops = [
            # PFC — full canonical microcircuit: L2/3, L4, L5, PV+, SST+, VIP+
            ('pfc_l23', 100, 'ctx_l23_pyr'),
            ('pfc_l4', 60, 'ctx_l4_ss'),
            ('pfc_l5', 100, 'ctx_l5b_pyr'),
            ('pfc_pv', 50, 'pv_fsi'),
            ('pfc_sst', 25, 'sst'),
            ('pfc_vip', 15, 'vip'),
            # Sensory cortex — same canonical microcircuit
            ('sens_l23', 100, 'ctx_l23_pyr'),
            ('sens_l4', 60, 'ctx_l4_ss'),
            ('sens_l5', 100, 'ctx_l5b_pyr'),
            ('sens_pv', 50, 'pv_fsi'),
            ('sens_sst', 25, 'sst'),
            ('sens_vip', 15, 'vip'),
            # Entorhinal cortex — gateway to hippocampus
            ('ec', 80, 'ec_stellate'),
            # Hippocampus — trisynaptic loop: EC→DG→CA3→CA1
            ('ca3', 160, 'ca3_pyr'),
            ('ca3_in', 25, 'pv_fsi'),
            ('ca1', 160, 'ca1_pyr'),
            ('ca1_in', 25, 'pv_fsi'),
            ('dg', 90, 'dg_granule'),
            ('dg_in', 15, 'pv_fsi'),
            # Thalamus — relay (burst/tonic) + reticular (oscillatory)
            ('thal_relay', 120, 'thal_relay'),
            ('thal_retic', 60, 'thal_retic'),
            # Basal ganglia — complete direct+indirect pathways
            ('d1_msn', 80, 'msn'),
            ('d2_msn', 80, 'msn'),
            ('gpi', 50, 'gpi'),
            ('stn', 40, 'stn'),  # subthalamic nucleus (indirect pathway)
            # Amygdala
            ('amyg_pyr', 80, 'amyg_pyr'),
            ('amyg_in', 30, 'pv_fsi'),
            # Cerebellum
            ('purkinje', 120, 'purkinje'),
            ('granule', 300, 'cb_granule'),
            ('deep_nuc', 60, 'dcn'),
        ]

        # Group by cell_type — each cell type with its own SWC morphology is a separate batch.
        # Cell types sharing the same algorithmic morphology (morph_type + n_comp) can merge.
        from collections import OrderedDict
        topo_groups = OrderedDict()
        for name, n, ct in sub_pops:
            config = CELL_TYPES[ct]
            if config.swc_file:
                # Real SWC morphology — unique tree per cell type, group by cell_type
                key = ct
            else:
                # Algorithmic morphology — group by (morph_type, n_comp)
                key = (config.morph_type, config.n_comp)
            topo_groups.setdefault(key, []).append((name, n, ct))

        self._merged_groups = []
        total_neurons = 0
        total_comps = 0

        for group_key, members in topo_groups.items():
            total_n = sum(n for _, n, _ in members)
            cell_type_groups = [(ct, n) for _, n, ct in members]
            primary_ct = members[0][2]
            config = CELL_TYPES[primary_ct]

            if config.morph_type == 'swc':
                comps = self._get_swc_compartments(config)
            else:
                comps = build_cell_compartments(config)

            merged_name = '+'.join(name for name, _, _ in members)
            merged_group = NeuronGroup(merged_name, total_n, comps, primary_ct, self.device,
                                       cell_type_groups=cell_type_groups)
            self._merged_groups.append(merged_group)

            offset = 0
            for name, n, ct in members:
                view = NeuronGroupView(merged_group, offset, n, name)
                view.cell_type = ct
                self.neuron_groups[name] = view
                offset += n
                total_neurons += n
                total_comps += n * merged_group.n_comp
                print(f"  [+] {name:15s}: {n:4d} neurons x {merged_group.n_comp:4d} comp  ({ct})")

        print(f"\n  Total: {total_neurons} neurons, {total_comps} compartments")
        print(f"  Merged into {len(self._merged_groups)} batched groups (by tree topology)")

        print("\n[Brain] Wiring connections...")

        def connect(pre_name, post_name, prob, syn_type, weight, stdp_rule=None,
                    a_plus=0.008, a_minus=0.006, delay_category='within',
                    g_scale=1.0, target_location='proximal',
                    stp=None):
            """stp: tuple (U, tau_d, tau_f) for short-term plasticity or None"""
            conn = SynapticConnection(self.neuron_groups[pre_name],
                                      self.neuron_groups[post_name],
                                      prob, syn_type, weight, self.device,
                                      delay_category=delay_category,
                                      g_scale=g_scale,
                                      target_location=target_location)
            if stp is not None:
                conn.set_stp(*stp)
            self.connections.append(conn)
            if stdp_rule is not None:
                self.stdp_learners.append(STDPLearner(conn, a_plus=a_plus, a_minus=a_minus,
                                                       rule=stdp_rule))

        # ── PFC canonical cortical microcircuit ──
        # Feedforward: L4→L2/3→L5 (Douglas & Martin 2004)
        connect('pfc_l4', 'pfc_l23', 0.20, 'ampa', 1.0, 'standard',
                stp=(0.5, 800.0, 10.0))  # thalamocortical-like, depressing
        connect('pfc_l23', 'pfc_l5', 0.15, 'ampa', 1.0, 'standard',
                stp=(0.5, 200.0, 10.0))  # E→E depressing (BBP)
        connect('pfc_l5', 'pfc_l23', 0.08, 'ampa', 0.8, 'standard')
        # Recurrent within layers
        connect('pfc_l23', 'pfc_l23', 0.18, 'ampa', 1.0, 'standard',
                stp=(0.5, 200.0, 10.0))
        connect('pfc_l5', 'pfc_l5', 0.22, 'ampa', 1.0, 'standard',
                stp=(0.46, 525.0, 11.0))  # BBP L5→L5
        connect('pfc_l4', 'pfc_l4', 0.15, 'ampa', 1.0, 'standard',
                stp=(0.5, 671.0, 17.0))  # BBP L4→L4
        # PV+ soma-targeting inhibition (all layers excite PV, PV inhibits all)
        connect('pfc_l5', 'pfc_pv', 0.30, 'ampa', 1.0, stp=(0.25, 700.0, 20.0))
        connect('pfc_l23', 'pfc_pv', 0.25, 'ampa', 1.0, stp=(0.25, 700.0, 20.0))
        connect('pfc_l4', 'pfc_pv', 0.25, 'ampa', 1.0, stp=(0.25, 700.0, 20.0))
        connect('pfc_pv', 'pfc_l5', 0.60, 'gaba', 2.0, stp=(0.25, 700.0, 20.0))
        connect('pfc_pv', 'pfc_l23', 0.60, 'gaba', 2.0, stp=(0.25, 700.0, 20.0))
        connect('pfc_pv', 'pfc_l4', 0.60, 'gaba', 2.0)
        connect('pfc_pv', 'pfc_pv', 0.30, 'gaba', 1.5)
        # SST dendrite-targeting (E→SST facilitating, BBP)
        connect('pfc_l5', 'pfc_sst', 0.20, 'ampa', 1.0, stp=(0.05, 100.0, 1500.0))
        connect('pfc_l23', 'pfc_sst', 0.15, 'ampa', 1.0, stp=(0.03, 100.0, 1000.0))
        connect('pfc_sst', 'pfc_l5', 0.40, 'gaba', 1.5, target_location='distal')
        connect('pfc_sst', 'pfc_l23', 0.40, 'gaba', 1.5, target_location='distal')
        connect('pfc_sst', 'pfc_sst', 0.20, 'gaba', 1.0)
        # VIP disinhibitory circuit: VIP→SST (He et al. 2016, Pfeffer et al. 2013)
        connect('pfc_l23', 'pfc_vip', 0.15, 'ampa', 1.0)
        connect('pfc_vip', 'pfc_sst', 0.50, 'gaba', 2.0)  # VIP strongly inhibits SST
        connect('pfc_vip', 'pfc_vip', 0.20, 'gaba', 1.0)

        # ── Sensory cortex canonical microcircuit (same structure) ──
        connect('sens_l4', 'sens_l23', 0.20, 'ampa', 1.0, 'standard',
                stp=(0.5, 800.0, 10.0))
        connect('sens_l23', 'sens_l5', 0.15, 'ampa', 1.0, 'standard',
                stp=(0.5, 200.0, 10.0))
        connect('sens_l5', 'sens_l23', 0.08, 'ampa', 0.8, 'standard')
        connect('sens_l23', 'sens_l23', 0.18, 'ampa', 1.0, 'standard',
                stp=(0.5, 200.0, 10.0))
        connect('sens_l5', 'sens_l5', 0.22, 'ampa', 1.0, 'standard',
                stp=(0.46, 525.0, 11.0))
        connect('sens_l4', 'sens_l4', 0.15, 'ampa', 1.0, 'standard',
                stp=(0.5, 671.0, 17.0))
        connect('sens_l5', 'sens_pv', 0.30, 'ampa', 1.0, stp=(0.25, 700.0, 20.0))
        connect('sens_l23', 'sens_pv', 0.25, 'ampa', 1.0, stp=(0.25, 700.0, 20.0))
        connect('sens_l4', 'sens_pv', 0.25, 'ampa', 1.0, stp=(0.25, 700.0, 20.0))
        connect('sens_pv', 'sens_l5', 0.60, 'gaba', 2.0, stp=(0.25, 700.0, 20.0))
        connect('sens_pv', 'sens_l23', 0.60, 'gaba', 2.0, stp=(0.25, 700.0, 20.0))
        connect('sens_pv', 'sens_l4', 0.60, 'gaba', 2.0)
        connect('sens_pv', 'sens_pv', 0.30, 'gaba', 1.5)
        connect('sens_l5', 'sens_sst', 0.20, 'ampa', 1.0, stp=(0.05, 100.0, 1500.0))
        connect('sens_l23', 'sens_sst', 0.15, 'ampa', 1.0, stp=(0.03, 100.0, 1000.0))
        connect('sens_sst', 'sens_l5', 0.40, 'gaba', 1.5, target_location='distal')
        connect('sens_sst', 'sens_l23', 0.40, 'gaba', 1.5, target_location='distal')
        connect('sens_sst', 'sens_sst', 0.20, 'gaba', 1.0)
        connect('sens_l23', 'sens_vip', 0.15, 'ampa', 1.0)
        connect('sens_vip', 'sens_sst', 0.50, 'gaba', 2.0)
        connect('sens_vip', 'sens_vip', 0.20, 'gaba', 1.0)

        # ── Hippocampus — pathway-specific synapses ──
        # Mossy fiber (DG→CA3): giant synapse, 5x conductance, strong facilitation
        # (Salin et al. 1996: U=0.15, tau_f=1000ms)
        connect('dg', 'ca3', 0.15, 'ampa', 1.0, 'calcium', g_scale=5.0,
                stp=(0.15, 200.0, 1000.0))  # facilitating
        # CA3 recurrent (attractor network — calcium-based plasticity, BBP standard)
        connect('ca3', 'ca3', 0.25, 'ampa', 1.0, 'calcium')
        # Schaffer collateral (CA3→CA1): mild depression (Dobrunz & Stevens 1997)
        # U≈0.25, τ_d≈700ms — earlier tuning (0.5, 400) was over-depressing.
        connect('ca3', 'ca1', 0.20, 'ampa', 1.0, 'calcium',
                stp=(0.25, 700.0, 50.0))  # depressing
        connect('ca1', 'ca1', 0.10, 'ampa', 1.0, 'calcium')
        # Basket cell feedback inhibition (E→I→E)
        connect('ca3', 'ca3_in', 0.30, 'ampa', 1.0)
        connect('ca3_in', 'ca3', 0.60, 'gaba', 2.0)
        connect('ca3_in', 'ca3_in', 0.30, 'gaba', 1.5)
        connect('ca1', 'ca1_in', 0.30, 'ampa', 1.0)
        connect('ca1_in', 'ca1', 0.60, 'gaba', 2.0)
        connect('ca1_in', 'ca1_in', 0.30, 'gaba', 1.5)
        connect('dg', 'dg_in', 0.50, 'ampa', 1.5)  # stronger E→I for small population
        connect('dg_in', 'dg', 0.60, 'gaba', 2.0)
        connect('dg_in', 'dg_in', 0.30, 'gaba', 1.5)

        # ── Thalamus ──
        connect('thal_relay', 'thal_retic', 0.30, 'ampa', 1.0)
        connect('thal_retic', 'thal_relay', 0.35, 'gaba', 2.0)
        connect('thal_retic', 'thal_retic', 0.20, 'gaba', 1.5)

        # ── Basal ganglia — direct + indirect pathways (Albin et al. 1989) ──
        # Direct: D1 MSN → GPi (inhibitory)
        connect('d1_msn', 'gpi', 0.20, 'gaba', 2.0, 'dopamine')
        # Indirect: D2 MSN → GPe(approx STN) → GPi
        connect('d2_msn', 'stn', 0.15, 'gaba', 2.0, 'dopamine')  # D2→GPe→STN (simplified)
        connect('stn', 'gpi', 0.25, 'ampa', 1.0)   # STN→GPi (glutamatergic, excitatory)
        connect('stn', 'stn', 0.10, 'ampa', 0.5)    # STN recurrent
        connect('gpi', 'stn', 0.10, 'gaba', 1.5)    # GPi→STN feedback
        connect('gpi', 'gpi', 0.10, 'gaba', 2.0)
        connect('d1_msn', 'd1_msn', 0.30, 'gaba', 3.0)
        connect('d2_msn', 'd2_msn', 0.30, 'gaba', 3.0)

        # ── Amygdala ──
        connect('amyg_pyr', 'amyg_pyr', 0.20, 'ampa', 1.0, 'hebbian')
        connect('amyg_pyr', 'amyg_in', 0.30, 'ampa', 1.0)  # balanced E→I (avoid depol block)
        connect('amyg_in', 'amyg_pyr', 0.50, 'gaba', 2.0)

        # ── Cerebellum — pathway-specific ──
        # Parallel fiber (granule→Purkinje): weak, depressing (Kreitzer & Regehr 2000)
        connect('granule', 'purkinje', 0.05, 'ampa', 1.0, 'standard', g_scale=0.3,
                stp=(0.6, 300.0, 20.0))  # depressing
        connect('purkinje', 'deep_nuc', 0.15, 'gaba', 2.0)
        connect('deep_nuc', 'granule', 0.10, 'ampa', 1.0)
        connect('purkinje', 'purkinje', 0.20, 'gaba', 3.0)
        connect('granule', 'granule', 0.10, 'gaba', 2.0)

        # ── Between-region connections (tract-based delays from white matter physics) ──
        # Sensory→PFC: corticocortical association fibers
        connect('sens_l5', 'pfc_l23', 0.08, 'ampa', 0.8, 'standard', delay_category='corticocortical')
        # Thalamocortical: internal capsule, medium myelinated
        connect('thal_relay', 'sens_l4', 0.15, 'ampa', 1.0, delay_category='thalamocortical',
                stp=(0.5, 800.0, 10.0))
        connect('thal_relay', 'pfc_l4', 0.10, 'ampa', 1.0, delay_category='thalamocortical',
                stp=(0.5, 800.0, 10.0))
        # Corticothalamic: internal capsule feedback
        connect('sens_l5', 'thal_relay', 0.10, 'ampa', 0.8, delay_category='corticothalamic')
        connect('pfc_l5', 'thal_relay', 0.08, 'ampa', 0.8, delay_category='corticothalamic')
        # Corticostriatal: internal capsule to striatum
        connect('pfc_l5', 'd1_msn', 0.10, 'ampa', 0.8, 'dopamine', delay_category='corticostriatal',
                g_scale=1.5, stp=(0.2, 200.0, 600.0))
        connect('pfc_l5', 'd2_msn', 0.10, 'ampa', 0.8, 'dopamine', delay_category='corticostriatal',
                g_scale=1.5, stp=(0.2, 200.0, 600.0))
        # Hyperdirect: cortex→STN, fast myelinated
        connect('pfc_l5', 'stn', 0.08, 'ampa', 0.8, delay_category='hyperdirect')
        # Pallidothalamic: ansa lenticularis / fasciculus lenticularis
        connect('gpi', 'thal_relay', 0.15, 'gaba', 2.0, delay_category='pallidothalamic')
        # ── Entorhinal cortex ↔ Hippocampus (perforant path — angular bundle) ──
        connect('sens_l5', 'ec', 0.10, 'ampa', 0.8, 'standard', delay_category='corticocortical')
        connect('pfc_l5', 'ec', 0.06, 'ampa', 0.8, delay_category='corticocortical')
        # Perforant path: EC → hippocampus (thin, unmyelinated)
        connect('ec', 'dg', 0.12, 'ampa', 1.0, 'standard', delay_category='perforant')
        connect('ec', 'ca3', 0.06, 'ampa', 0.8, 'standard', delay_category='perforant')
        connect('ec', 'ca1', 0.08, 'ampa', 0.8, 'standard', delay_category='perforant',
                target_location='distal')
        # CA1 → EC: hippocampal output
        connect('ca1', 'ec', 0.08, 'ampa', 0.8, 'standard', delay_category='perforant')
        # PFC ↔ CA1: fornix (myelinated)
        connect('pfc_l5', 'ca1', 0.06, 'ampa', 0.8, 'standard', delay_category='fornix')
        connect('ca1', 'pfc_l5', 0.06, 'ampa', 0.8, 'standard', delay_category='fornix')
        # Cortex ↔ Amygdala: uncinate fasciculus
        connect('sens_l5', 'amyg_pyr', 0.08, 'ampa', 0.8, 'hebbian', delay_category='uncinate')
        connect('amyg_pyr', 'pfc_l5', 0.06, 'ampa', 0.8, delay_category='uncinate')
        connect('pfc_l5', 'amyg_pyr', 0.06, 'ampa', 0.8, delay_category='uncinate')
        # Cortex → Cerebellum: corticopontocerebellar tract
        connect('pfc_l5', 'granule', 0.05, 'ampa', 0.8, delay_category='corticopontine')
        # Cerebellum → Thalamus: superior cerebellar peduncle
        connect('deep_nuc', 'thal_relay', 0.08, 'ampa', 0.8, delay_category='cerebellothalamic')
        connect('ca3', 'deep_nuc', 0.10, 'ampa', 0.8, delay_category='fornix')
        connect('thal_relay', 'gpi', 0.08, 'ampa', 0.8, delay_category='thalamocortical')

        # ── Structured connectivity for PFC L5 (Wang 2002 working memory) ──
        w_plus = 1.7
        f_selective = 0.15
        w_minus = 1.0 - f_selective * (w_plus - 1.0) / (1.0 - f_selective)
        pfc_l5_group = self.neuron_groups['pfc_l5']
        n_pfc = pfc_l5_group.n_neurons
        group_size = max(1, n_pfc // 4)
        for conn in self.connections:
            if (hasattr(conn.pre, 'name') and conn.pre.name == 'pfc_l5' and
                hasattr(conn.post, 'name') and conn.post.name == 'pfc_l5' and
                conn.syn_type == 'ampa'):
                for si in range(conn.n_synapses):
                    pre_n = conn.pre_idx[si].item()
                    post_n = conn.post_idx[si].item()
                    pre_group = pre_n // group_size
                    post_group_id = post_n // group_size
                    n_groups = n_pfc // group_size
                    if pre_group < n_groups and post_group_id < n_groups:
                        if pre_group == post_group_id:
                            conn.weights[si] = w_plus
                        else:
                            conn.weights[si] = w_minus
                print(f"  [+] PFC L5 structured weights: w+={w_plus}, w-={w_minus:.3f}, "
                      f"f={f_selective}, {n_pfc//group_size} pools of {group_size}")
                break

        n_syn = sum(c.n_synapses for c in self.connections)
        print(f"  Total: {len(self.connections)} connection types, {n_syn} synapses")
        print(f"  STDP learners: {len(self.stdp_learners)}")

        # ── Gap junctions between PV interneurons ──
        print("\n[Brain] Building gap junctions for PV interneurons...")
        self.gap_junctions = []  # list of (group, neuron_i, neuron_j) pairs
        g_gap_nS = 0.5  # nS
        self.g_gap = g_gap_nS * 1e-3  # convert to mS for unit consistency
        for pv_name in ['pfc_pv', 'sens_pv', 'ca3_in', 'ca1_in', 'dg_in']:
            pv = self.neuron_groups[pv_name]
            n_pv = pv.n_neurons
            # Random gap junction connectivity (prob=0.3)
            gap_mask = torch.rand(n_pv, n_pv, device=self.device) < 0.3
            # Only upper triangle (avoid duplicates), no self-connections
            gap_mask = torch.triu(gap_mask, diagonal=1)
            gi, gj = torch.where(gap_mask)
            if len(gi) > 0:
                self.gap_junctions.append((pv_name, gi, gj))
                print(f"  [+] {pv_name}: {len(gi)} gap junction pairs (g_gap={g_gap_nS} nS)")

        # ── Poisson background drive replaces tonic current ──
        # Real neurons are kept near threshold by ongoing synaptic bombardment,
        # not by constant depolarizing current.
        # 800 independent Poisson processes at 3 Hz each = ~2400 Hz total per neuron
        # Each event delivers 2.1 nS AMPA to soma
        print("\n[Brain] Poisson background drive enabled (cell-type-specific rates from CellTypeConfig)")

        # ── Neuromodulation system ──
        self.neuromod = Neuromodulation(self.device)
        print("[Brain] Neuromodulation system initialized (DA, 5-HT, NE, ACh)")

        # ── Astrocytes (one per brain region) ──
        self.astrocytes = []
        region_representatives = ['pfc_l5', 'sens_l5', 'ca3', 'thal_relay',
                                  'd1_msn', 'amyg_pyr', 'purkinje']
        for rname in region_representatives:
            if rname in self.neuron_groups:
                astro = Astrocyte(rname, self.neuron_groups[rname], self.device)
                self.astrocytes.append(astro)
        print(f"[Brain] {len(self.astrocytes)} astrocytes initialized")

        # ── Structural plasticity tracking ──
        # Track which neuron pairs are connected for potential new synapse formation
        self._structural_timer = 0.0
        print("[Brain] Structural plasticity enabled (runs every 100ms)")

        print(f"\n[Brain] Build complete in {time.time() - t_start:.2f}s")

        mem_bytes = sum(g.V.nelement() * 4 + g.gates.nelement() * 4 + g.ca.nelement() * 4 +
                        g.g_channels.nelement() * 4 + g.g_axial.nelement() * 4
                        for g in self._merged_groups)
        print(f"[Brain] Estimated GPU memory: {mem_bytes / 1e6:.1f} MB")
        if self.device.type == 'cuda':
            print(f"[Brain] Actual GPU memory allocated: "
                  f"{torch.cuda.memory_allocated() / 1e6:.1f} MB")

    def present_pattern(self, pattern_id: int, target_group: str = 'sens_l5',
                        current_nA: float = 0.5, n_active: int = 20):
        group = self.neuron_groups[target_group]
        group.I_stim.zero_()
        torch.manual_seed(pattern_id * 137 + 42)
        indices = torch.randperm(group.n_neurons, device=self.device)[:n_active]
        group.I_stim[indices, 0] = current_nA * 1e-3  # nA -> uA for unit consistency

    def clear_stim(self):
        for g in self.neuron_groups.values():
            g.I_stim.zero_()

    def structural_plasticity_step(self):
        """Prune weak synapses and form new ones based on co-activity. Runs every ~100ms."""
        for conn in self.connections:
            if conn.n_synapses == 0:
                continue
            # Pruning: deactivate synapses with weight < 0.1
            weak = conn.weights < 0.1
            newly_pruned = weak & conn.active
            if newly_pruned.any():
                conn.active[newly_pruned] = False
                conn.weights[newly_pruned] = 0.0

            # Formation: check for co-active unconnected pairs
            # Only attempt for small groups (avoid huge computation)
            n_pre = conn.pre.n_neurons
            n_post = conn.post.n_neurons
            if n_pre * n_post > 50000:
                continue  # skip very large groups

            # Find recently active pre and post neurons
            pre_active = conn.pre.last_spike_time > (self.t - 50.0)
            post_active = conn.post.last_spike_time > (self.t - 50.0)
            if not pre_active.any() or not post_active.any():
                continue

            # Build connection matrix to find unconnected pairs
            connected = torch.zeros(n_pre, n_post, dtype=torch.bool, device=self.device)
            if conn.n_synapses > 0:
                valid_pre = conn.pre_idx.clamp(0, n_pre - 1)
                valid_post = conn.post_idx.clamp(0, n_post - 1)
                connected[valid_pre, valid_post] = True

            # Co-activity matrix
            co_active = pre_active.unsqueeze(1) & post_active.unsqueeze(0)
            candidates = co_active & ~connected
            if not candidates.any():
                continue

            # Form new synapses with probability proportional to co-activity (low rate)
            new_mask = candidates & (torch.rand(n_pre, n_post, device=self.device) < 0.01)
            new_pre, new_post = torch.where(new_mask)
            if len(new_pre) == 0:
                continue

            # Append new synapses
            n_new = len(new_pre)
            new_weights = torch.full((n_new,), 0.5, device=self.device)
            conn.pre_idx = torch.cat([conn.pre_idx, new_pre])
            conn.post_idx = torch.cat([conn.post_idx, new_post])
            conn.weights = torch.cat([conn.weights, new_weights])
            conn.active = torch.cat([conn.active, torch.ones(n_new, dtype=torch.bool, device=self.device)])
            if conn.syn_type == 'gaba':
                new_tgt = torch.zeros(n_new, dtype=torch.long, device=self.device)
            else:
                max_comp = min(5, conn.post.n_comp)
                new_tgt = torch.randint(0, max_comp, (n_new,), device=self.device)
            conn.target_comp = torch.cat([conn.target_comp, new_tgt])
            # Assign delays for new synapses (match existing synapse delays)
            mean_delay = conn.delays.mean().item() if conn.delays.numel() > 0 else 1.0
            jitter = mean_delay * 0.1
            new_delays = torch.empty(n_new, device=self.device).normal_(mean_delay, jitter).clamp(min=0.5)
            conn.delays = torch.cat([conn.delays, new_delays])
            new_delay_steps = (new_delays / DT).round().long().clamp(min=1)
            conn.delay_steps = torch.cat([conn.delay_steps, new_delay_steps])
            # Expand STP state variables if STP is enabled
            if conn.stp_u > 0:
                conn.stp_x = torch.cat([conn.stp_x, torch.ones(n_new, device=self.device)])
                conn.stp_u_state = torch.cat([conn.stp_u_state, torch.zeros(n_new, device=self.device)])
                conn.stp_last_spike = torch.cat([conn.stp_last_spike, torch.full((n_new,), -1000.0, device=self.device)])
            # Expand spike queue columns
            old_queue = conn._spike_queue
            new_queue = torch.zeros(conn._queue_len, conn.n_synapses + n_new,
                                    dtype=torch.bool, device=self.device)
            new_queue[:, :conn.n_synapses] = old_queue
            conn._spike_queue = new_queue
            conn.n_synapses += n_new

    def _apply_gap_junctions(self):
        """Apply electrical synapses (gap junctions) between PV interneuron pairs."""
        if not hasattr(self, 'gap_junctions'):
            return
        for pv_name, gi, gj in self.gap_junctions:
            pv = self.neuron_groups[pv_name]
            # Get soma voltages for connected pairs
            V_i = pv.V[gi, 0]  # soma compartment
            V_j = pv.V[gj, 0]
            I_gap = self.g_gap * (V_i - V_j)  # mS * mV = uA
            # Bidirectional: subtract from i, add to j (current flows from high to low V)
            # I_gap > 0 means V_i > V_j, so current flows i->j
            # Neuron i loses current, neuron j gains current
            pv.I_ext[gi, 0] -= I_gap
            pv.I_ext[gj, 0] += I_gap

    def _apply_neuromodulation(self):
        """Apply neuromodulatory effects to relevant groups each timestep."""
        if not hasattr(self, 'neuromod'):
            return
        nm = self.neuromod
        nm.step()

        # 5-HT modulates GABA conductances
        gaba_mult = nm.get_gaba_multiplier()
        for conn in self.connections:
            if conn.syn_type == 'gaba':
                conn.gaba_multiplier = gaba_mult.item() if isinstance(gaba_mult, torch.Tensor) else gaba_mult

        # NE modulates signal-to-noise: boost background current
        ne_boost = nm.get_ne_background_boost()
        if ne_boost > 1e-6:
            for group in self._merged_groups:
                group.I_ext[:, 0] += ne_boost

        # ACh modulates thalamic gating
        ach_gain = nm.get_thalamic_gain()
        for conn in self.connections:
            # Boost AMPA on thalamic relay outputs
            if hasattr(conn.pre, 'name') and 'thal_relay' in conn.pre.name and conn.syn_type == 'ampa':
                # Temporarily scale weights are handled via gaba_multiplier pattern
                # For AMPA, we scale the weight at propagation time via a similar mechanism
                pass  # ACh effect handled through thalamic relay excitability below
        # Increase thalamic relay excitability directly
        if 'thal_relay' in self.neuron_groups:
            thal = self.neuron_groups['thal_relay']
            ach_val = ach_gain.item() if isinstance(ach_gain, torch.Tensor) else ach_gain
            if ach_val > 1.01:
                thal.I_ext[:, 0] += (ach_val - 1.0) * 0.5e-3  # small depolarizing boost

    def run(self, duration_ms: float, print_interval_ms: float = 50.0):
        n_steps = int(duration_ms / DT)
        print_interval = max(1, int(print_interval_ms / DT))
        astro_interval = max(1, int(10.0 / DT))        # astrocytes every 10ms
        struct_interval = max(1, int(100.0 / DT))       # structural plasticity every 100ms

        for step in range(n_steps):
            # Apply gap junctions (electrical synapses)
            self._apply_gap_junctions()

            # Apply neuromodulation effects
            self._apply_neuromodulation()

            # Poisson background drive — cell-type-specific rates with per-population overrides
            # Small interneuron populations in subcortical areas need extra drive to compensate
            # for fewer excitatory afferents (in real brains they receive region-specific input)
            # Overrides retuned after C1 (I_ext no longer accumulates → no false depol
            # block on PV), C2 (GIRK no longer triple-counted → less K+ suppression),
            # and H2 (NaP back to BBP canonical → cortex/hippocampus no longer propped
            # up by an over-active persistent Na). Most values are now closer to the
            # per-cell bg_rate default; overrides remain where the group's network
            # context (small pop, few afferents) still biases drive requirements.
            _bg_overrides = {
                'amyg_in': (35000.0, 2.5e-3),
                'dg_in': (6000.0, 1.5e-3),
                'ca3_in': (2500.0, 1.0e-3),
                'ca1_in': (3500.0, 1.0e-3),
                'deep_nuc': (8000.0, 3.0e-3),
                'gpi': (10000.0, 2.0e-3),
                'sens_vip': (40.0, 0.8e-3),
                'purkinje': (120000.0, 5.0e-3),
                'pfc_sst': (2000.0, 0.8e-3),
                'sens_sst': (2500.0, 0.9e-3),
                'stn': (1000.0, 1.0e-3),
                'thal_relay': (32000.0, 4.0e-3),
                # EC stellate + L4 spiny stellate are intrinsically K+-dominated
                # (high SKv3/Im); need massive drive to spike at physiological rates.
                'ec': (150000.0, 2.5e-3),
                'pfc_l4': (120000.0, 2.5e-3),
                'sens_l4': (120000.0, 2.5e-3),
            }
            for name, group in self.neuron_groups.items():
                cfg = CELL_TYPES[group.cell_type]
                bg_rate, bg_g = _bg_overrides.get(name, (cfg.bg_rate, cfg.bg_g))
                n_events = torch.poisson(torch.full((group.n_neurons,), bg_rate * DT * 0.001,
                                                     device=self.device))
                n_prox = max(1, min(group.n_comp // 5, 40))
                per_comp = bg_g / n_prox
                for ci in range(n_prox):
                    group.g_ampa[:, ci] += n_events * per_comp

            # Step all neuron groups
            for group in self._merged_groups:
                group.step(self.t, DT)

            # Enqueue spikes into delay buffers, then propagate (dequeue)
            for conn in self.connections:
                conn.enqueue_spikes()
            for conn in self.connections:
                conn.propagate(self.t)

            # Trace-based STDP. Traces decay per-step (inside NeuronGroup.step) and
            # spike_flags_accum OR-accumulates window spikes. The weight update is
            # coarsened to every 4 steps (0.1 ms) to amortize per-learner gather
            # cost; traces τ ≥ 16.8 ms so the cadence discretization is negligible.
            if step % 4 == 0:
                for learner in self.stdp_learners:
                    learner.update_step()
                # Clear the accumulator after all learners have read it.
                for group in self._merged_groups:
                    group.spike_flags_accum.zero_()

            self.t += DT
            self.step_count += 1

            # Astrocyte update every 10ms
            if hasattr(self, 'astrocytes') and (step + 1) % astro_interval == 0:
                for astro in self.astrocytes:
                    astro.step(10.0, self.t)
                    astro.apply_gliotransmitter()

            # Structural plasticity every 100ms
            if hasattr(self, '_structural_timer'):
                self._structural_timer += DT
                if self._structural_timer >= 100.0:
                    self.structural_plasticity_step()
                    self._structural_timer = 0.0

            if (step + 1) % print_interval == 0:
                self._print_status((step + 1) * DT, duration_ms)

    def _print_status(self, elapsed_ms: float, total_ms: float):
        region_groups = {
            'PFC': ['pfc_l23', 'pfc_l4', 'pfc_l5', 'pfc_pv', 'pfc_sst', 'pfc_vip'],
            'Sens': ['sens_l23', 'sens_l4', 'sens_l5', 'sens_pv', 'sens_sst', 'sens_vip'],
            'EC': ['ec'],
            'Hipp': ['ca3', 'ca3_in', 'ca1', 'ca1_in', 'dg', 'dg_in'],
            'Thal': ['thal_relay', 'thal_retic'],
            'BG': ['d1_msn', 'd2_msn', 'gpi', 'stn'],
            'Amyg': ['amyg_pyr', 'amyg_in'],
            'Cere': ['purkinje', 'granule', 'deep_nuc'],
        }
        parts = []
        for rname, gnames in region_groups.items():
            spk = sum(self.neuron_groups[gn].spike_count.sum().item() for gn in gnames if gn in self.neuron_groups)
            nn = sum(self.neuron_groups[gn].n_neurons for gn in gnames if gn in self.neuron_groups)
            rate = spk / max(1, nn) / max(0.001, elapsed_ms) * 1000.0  # instantaneous rate
            parts.append(f"{rname}:{rate:5.1f}Hz")
        print(f"  t={self.t:7.1f}ms [{elapsed_ms:.0f}/{total_ms:.0f}ms] | {'|'.join(parts)}")

    def update_weights(self, dopamine=1.0):
        """Set DA level for phasic-reward learners. Returns running |Δw| since last call.

        Actual STDP happens per-step inside the run loop (trace-based). This function
        just reports the cumulative weight change and updates the DA multiplier used
        by dopamine-rule learners for upcoming steps.
        """
        # Incorporate neuromodulatory DA into STDP learning rate
        da_mult = self.neuromod.get_stdp_lr_multiplier() if hasattr(self, 'neuromod') else 1.0
        effective_da = dopamine * da_mult
        for learner in self.stdp_learners:
            learner.set_dopamine(effective_da)
        # Report |Δw| since the last weight snapshot (set by caller via snapshot_weights)
        if not hasattr(self, '_w_snapshot'):
            self._w_snapshot = {id(l.conn): l.conn.weights.clone() for l in self.stdp_learners}
            return 0.0
        total_dw = 0.0
        for learner in self.stdp_learners:
            prev = self._w_snapshot.get(id(learner.conn))
            cur = learner.conn.weights
            if prev is None or prev.shape != cur.shape:
                self._w_snapshot[id(learner.conn)] = cur.clone()
                continue
            total_dw += (cur - prev).abs().sum().item()
            self._w_snapshot[id(learner.conn)] = cur.clone()
        return total_dw

    def reset_spike_counts(self):
        for g in self.neuron_groups.values():
            g.spike_count.zero_()

    def clear_synaptic_conductances(self):
        """Zero all synaptic conductances to eliminate carryover between trials."""
        for g in self._merged_groups:
            g.g_ampa.zero_()
            g.g_nmda.zero_()
            g.g_gaba.zero_()
            g.g_gaba_b.zero_()
            g.mglur.zero_()

    def test_recall(self, pattern_id: int, n_active=20, duration_ms=200.0, partial_frac=0.5):
        """Test pattern completion: stimulate partial cue, check if full pattern activates.
        Checks both sensory cortex (direct) and downstream PFC/hippocampus (propagated)."""
        sens = self.neuron_groups['sens_l5']
        pfc = self.neuron_groups['pfc_l5']
        ca3 = self.neuron_groups['ca3']

        torch.manual_seed(pattern_id * 137 + 42)
        full_indices = torch.randperm(sens.n_neurons, device=self.device)[:n_active]
        n_partial = max(1, int(n_active * partial_frac))
        partial_indices = full_indices[:n_partial]

        # Apply stimulus to partial cue neurons (soma injection)
        sens.I_stim[partial_indices, 0] = 5.0e-3  # 5 nA — strong enough for 200-comp neurons

        # Reset spike counts for all regions
        self.reset_spike_counts()

        # Run longer (200ms) — Poisson drive continues during recall via run() loop
        self.run(duration_ms, print_interval_ms=duration_ms + 1)

        # Check sensory completion (unstimulated pattern neurons fire?)
        sens_response = sens.spike_count > 0
        missing = full_indices[n_partial:]
        sens_completed = sens_response[missing].float().mean().item() if len(missing) > 0 else 1.0

        # Check PFC response (did the pattern propagate to PFC?)
        pfc_active = (pfc.spike_count > 0).float().mean().item()

        # Check hippocampal response
        ca3_active = (ca3.spike_count > 0).float().mean().item()

        # Check specificity — how many NON-pattern neurons fired?
        all_sens_active = sens_response.sum().item()
        specificity = min(1.0, n_active / max(1, all_sens_active))

        # Combined score: sensory completion + downstream propagation + specificity
        score = 0.4 * sens_completed + 0.3 * pfc_active + 0.2 * ca3_active + 0.1 * specificity

        # Print detailed breakdown
        print(f"    Sens completion: {sens_completed:.1%} | PFC active: {pfc_active:.1%} | "
              f"CA3 active: {ca3_active:.1%} | Specificity: {specificity:.1%}")

        # Clear the stimulus
        sens.I_stim[partial_indices, 0] = 0.0

        return score

    def save(self, filepath: str):
        state = {'t': self.t, 'step_count': self.step_count}
        for name, group in self.neuron_groups.items():
            state[f'group_{name}_V'] = group.V.cpu()
            state[f'group_{name}_gates'] = group.gates.cpu()
            state[f'group_{name}_ca'] = group.ca.cpu()
            state[f'group_{name}_spikes'] = group.spike_count.cpu()
        for i, conn in enumerate(self.connections):
            state[f'conn_{i}_weights'] = conn.weights.cpu()
        torch.save(state, filepath)
        print(f"[Brain] State saved to {filepath}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 70)
    print("GPU-ACCELERATED MINIATURE BRAIN SIMULATOR")
    print("Hay 2011 L5b biophysics | Hines solver | STDP learning")
    print("=" * 70)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    brain = Brain(device='cuda')
    brain.build()

    n_patterns = 4
    n_epochs = 5
    train_duration = 100.0   # ms per pattern (longer for more spike pairs)
    test_duration = 200.0    # ms for recall test (enough for propagation)

    print("\n" + "=" * 70)
    print("TRAINING PHASE")
    print(f"Patterns: {n_patterns} | Epochs: {n_epochs} | Duration: {train_duration}ms/pattern")
    print("=" * 70)

    # Track cumulative training spikes separately
    training_spikes = {name: 0 for name in brain.neuron_groups}

    for epoch in range(n_epochs):
        print(f"\n--- Epoch {epoch + 1}/{n_epochs} ---")
        epoch_start = time.time()

        for pat_id in range(n_patterns):
            brain.present_pattern(pat_id, 'sens_l5', current_nA=5.0, n_active=20)
            brain.reset_spike_counts()
            print(f"\n  Pattern {pat_id}:")
            brain.run(train_duration, print_interval_ms=100.0)
            # Accumulate training spike counts
            for name, group in brain.neuron_groups.items():
                training_spikes[name] += group.spike_count.sum().item()
            dopamine = 1.0 + 0.5 * (pat_id % 2)
            brain.neuromod.reward_signal(dopamine * 0.5)
            brain.neuromod.attention_signal(0.3)
            brain.neuromod.arousal_signal(0.2)
            dw = brain.update_weights(dopamine)
            print(f"  Weight change: {dw:.4f}")
            brain.clear_stim()
            brain.run(10.0, print_interval_ms=200.0)  # inter-pattern gap

        epoch_time = time.time() - epoch_start
        print(f"\n  Epoch {epoch + 1} completed in {epoch_time:.2f}s")
        total_w = sum(l.conn.weights.sum().item() for l in brain.stdp_learners)
        n_w = sum(l.conn.n_synapses for l in brain.stdp_learners)
        if n_w > 0:
            print(f"  Average synaptic weight: {total_w / n_w:.4f}")

    # Print training spike totals
    print("\n  Training spike totals (cumulative across all epochs):")
    for name in sorted(training_spikes):
        g = brain.neuron_groups[name]
        print(f"    {name:15s}: {training_spikes[name]:8.0f} spikes ({training_spikes[name]/g.n_neurons:.1f}/neuron)")

    print("\n" + "=" * 70)
    print("MEMORY TEST PHASE")
    print(f"Testing pattern completion with 50% partial cues ({test_duration}ms per test)")
    print("=" * 70)

    results = []
    for pat_id in range(n_patterns):
        brain.clear_stim()
        brain.clear_synaptic_conductances()  # eliminate NMDA/GABA carryover
        brain.run(500.0, print_interval_ms=600.0)  # 500ms settling (>5x NMDA tau)
        print(f"\n  Pattern {pat_id}:")
        accuracy = brain.test_recall(pat_id, n_active=20, duration_ms=test_duration, partial_frac=0.5)
        results.append(accuracy)
        print(f"    Overall score: {accuracy:.1%}")

    print(f"\n  Mean pattern completion: {sum(results) / len(results):.1%}")

    print("\n" + "=" * 70)
    print("FINAL STATISTICS")
    print("=" * 70)
    print(f"\n  Simulation time: {brain.t:.1f} ms")
    print(f"  Total steps: {brain.step_count}")
    print(f"  dt: {DT} ms")

    print("\n  Training spike counts by group (cumulative across all epochs):")
    for name in sorted(training_spikes):
        g = brain.neuron_groups[name]
        total = training_spikes[name]
        per_neuron = total / g.n_neurons
        # Compute mean rate: total spikes / n_neurons / total_training_time
        total_train_time_s = (n_epochs * n_patterns * train_duration) / 1000.0
        rate = per_neuron / total_train_time_s if total_train_time_s > 0 else 0.0
        print(f"    {name:15s}: total={total:8.0f}  per_neuron={per_neuron:6.1f}  "
              f"rate={rate:5.1f}Hz  neurons={g.n_neurons:4d}  comp={g.n_comp:4d}")

    print("\n  Synaptic weight summary:")
    for learner in brain.stdp_learners:
        w = learner.conn.weights
        print(f"    {learner.conn.pre.name:12s} -> {learner.conn.post.name:12s}: "
              f"mean={w.mean():.4f}  std={w.std():.4f}  "
              f"min={w.min():.4f}  max={w.max():.4f}  "
              f"n={learner.conn.n_synapses}  rule={learner.rule}")

    if brain.device.type == 'cuda':
        print(f"\n  Peak GPU memory: {torch.cuda.max_memory_allocated() / 1e6:.1f} MB")

    save_path = '/home/mordiaky/Projects/Neuron-sim/brain_state.pt'
    brain.save(save_path)

    print("\n" + "=" * 70)
    print("SIMULATION COMPLETE")
    print("=" * 70)


if __name__ == '__main__':
    main()
