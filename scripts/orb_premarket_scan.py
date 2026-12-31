#!/usr/bin/env python3
"""
ORB Pre-Market Scan
===================
Run this at 9:00 AM every trading day.

Checks all global cues (crude, metals, Nasdaq, DXY, GIFT Nifty, VIX, gold),
maps them to affected NSE sectors, scores each stock, and outputs a ranked
watchlist for both equity MIS ORB and Nifty options ORB.

Usage:
    python3 scripts/orb_premarket_scan.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
import requests

warnings.filterwarnings('ignore')

# ============================================================================
# STOCK UNIVERSE — 110 stocks across 16 sectors
# Format: { NSE_SYMBOL: { sector, name, beta, fno, cues: [(cue, direction, weight)] } }
# cue direction: +1 = stock goes UP when cue goes UP, -1 = stock goes DOWN
# ============================================================================

STOCK_UNIVERSE = {
    # ── METALS & MINING ──────────────────────────────────────────────────────
    "TATASTEEL.NS":   {"name": "Tata Steel",          "sector": "Metals",   "beta": 1.8, "fno": True,  "price_approx": 150,  "cues": [("steel", +1), ("iron_ore", +1), ("china_pmi", +1)]},
    "JSWSTEEL.NS":    {"name": "JSW Steel",            "sector": "Metals",   "beta": 1.7, "fno": True,  "price_approx": 900,  "cues": [("steel", +1), ("iron_ore", +1)]},
    "HINDALCO.NS":    {"name": "Hindalco",             "sector": "Metals",   "beta": 1.6, "fno": True,  "price_approx": 650,  "cues": [("aluminum", +1), ("copper", +1)]},
    "VEDL.NS":        {"name": "Vedanta",              "sector": "Metals",   "beta": 1.9, "fno": True,  "price_approx": 450,  "cues": [("zinc", +1), ("copper", +1), ("aluminum", +1), ("crude", +0.3)]},
    "SAIL.NS":        {"name": "SAIL",                 "sector": "Metals",   "beta": 1.7, "fno": True,  "price_approx": 120,  "cues": [("steel", +1), ("iron_ore", +1)]},
    "NMDC.NS":        {"name": "NMDC",                 "sector": "Metals",   "beta": 1.5, "fno": True,  "price_approx": 220,  "cues": [("iron_ore", +1), ("steel", +1)]},
    "HINDCOPPER.NS":  {"name": "Hindustan Copper",     "sector": "Metals",   "beta": 1.9, "fno": True,  "price_approx": 250,  "cues": [("copper", +1)]},
    "NATIONALUM.NS":  {"name": "NALCO",                "sector": "Metals",   "beta": 1.7, "fno": True,  "price_approx": 190,  "cues": [("aluminum", +1)]},
    "HINDZINC.NS":    {"name": "Hindustan Zinc",       "sector": "Metals",   "beta": 1.6, "fno": True,  "price_approx": 450,  "cues": [("zinc", +1), ("silver", +1)]},
    "JINDALSTEL.NS":  {"name": "Jindal Steel & Power", "sector": "Metals",   "beta": 1.6, "fno": True,  "price_approx": 800,  "cues": [("steel", +1), ("iron_ore", +1)]},
    "WELCORP.NS":     {"name": "Welspun Corp",         "sector": "Metals",   "beta": 1.4, "fno": True,  "price_approx": 600,  "cues": [("steel", +1), ("crude", +0.5)]},

    # ── OIL & GAS / OMCs ─────────────────────────────────────────────────────
    "RELIANCE.NS":    {"name": "Reliance Industries",  "sector": "Oil&Gas",  "beta": 1.1, "fno": True,  "price_approx": 1250, "cues": [("crude", +0.3), ("nasdaq", +0.3)]},
    "ONGC.NS":        {"name": "ONGC",                 "sector": "Oil&Gas",  "beta": 1.3, "fno": True,  "price_approx": 240,  "cues": [("crude", +1)]},
    "BPCL.NS":        {"name": "BPCL",                 "sector": "OMC",      "beta": 1.5, "fno": True,  "price_approx": 310,  "cues": [("crude", -1)]},
    "HPCL.NS":        {"name": "HPCL",                 "sector": "OMC",      "beta": 1.6, "fno": True,  "price_approx": 380,  "cues": [("crude", -1)]},
    "IOC.NS":         {"name": "Indian Oil Corp",      "sector": "OMC",      "beta": 1.4, "fno": True,  "price_approx": 130,  "cues": [("crude", -1)]},
    "GAIL.NS":        {"name": "GAIL India",           "sector": "Oil&Gas",  "beta": 1.2, "fno": True,  "price_approx": 190,  "cues": [("crude", +0.5)]},
    "OIL.NS":         {"name": "Oil India",            "sector": "Oil&Gas",  "beta": 1.4, "fno": True,  "price_approx": 400,  "cues": [("crude", +1)]},
    "MRPL.NS":        {"name": "Mangalore Refinery",   "sector": "OMC",      "beta": 1.5, "fno": True,  "price_approx": 160,  "cues": [("crude", -1)]},

    # ── BANKS ─────────────────────────────────────────────────────────────────
    "HDFCBANK.NS":    {"name": "HDFC Bank",            "sector": "Banks",    "beta": 1.0, "fno": True,  "price_approx": 1700, "cues": [("fii_banks", +1), ("dxy", -0.3)]},
    "ICICIBANK.NS":   {"name": "ICICI Bank",           "sector": "Banks",    "beta": 1.1, "fno": True,  "price_approx": 1200, "cues": [("fii_banks", +1), ("dxy", -0.3)]},
    "KOTAKBANK.NS":   {"name": "Kotak Mahindra Bank",  "sector": "Banks",    "beta": 1.0, "fno": True,  "price_approx": 1800, "cues": [("fii_banks", +1)]},
    "AXISBANK.NS":    {"name": "Axis Bank",            "sector": "Banks",    "beta": 1.2, "fno": True,  "price_approx": 1100, "cues": [("fii_banks", +1)]},
    "SBIN.NS":        {"name": "State Bank of India",  "sector": "Banks",    "beta": 1.3, "fno": True,  "price_approx": 780,  "cues": [("fii_banks", +1)]},
    "BANKBARODA.NS":  {"name": "Bank of Baroda",       "sector": "Banks",    "beta": 1.4, "fno": True,  "price_approx": 230,  "cues": [("fii_banks", +1)]},
    "PNB.NS":         {"name": "Punjab National Bank", "sector": "Banks",    "beta": 1.5, "fno": True,  "price_approx": 100,  "cues": [("fii_banks", +1)]},
    "CANBK.NS":       {"name": "Canara Bank",          "sector": "Banks",    "beta": 1.4, "fno": True,  "price_approx": 100,  "cues": [("fii_banks", +1)]},
    "INDUSINDBK.NS":  {"name": "IndusInd Bank",        "sector": "Banks",    "beta": 1.4, "fno": True,  "price_approx": 900,  "cues": [("fii_banks", +1)]},
    "IDFCFIRSTB.NS":  {"name": "IDFC First Bank",      "sector": "Banks",    "beta": 1.6, "fno": True,  "price_approx": 65,   "cues": [("fii_banks", +1)]},
    "YESBANK.NS":     {"name": "Yes Bank",             "sector": "Banks",    "beta": 1.8, "fno": True,  "price_approx": 20,   "cues": [("fii_banks", +1)]},

    # ── NBFCs ────────────────────────────────────────────────────────────────
    "BAJFINANCE.NS":  {"name": "Bajaj Finance",        "sector": "NBFC",     "beta": 1.3, "fno": True,  "price_approx": 7000, "cues": [("fii_banks", +0.5)]},
    "BAJAJFINSV.NS":  {"name": "Bajaj Finserv",        "sector": "NBFC",     "beta": 1.2, "fno": True,  "price_approx": 1800, "cues": [("fii_banks", +0.5)]},
    "SHRIRAMFIN.NS":  {"name": "Shriram Finance",      "sector": "NBFC",     "beta": 1.5, "fno": True,  "price_approx": 650,  "cues": [("fii_banks", +0.5)]},
    "CHOLAFIN.NS":    {"name": "Cholamandalam Finance","sector": "NBFC",     "beta": 1.4, "fno": True,  "price_approx": 1300, "cues": [("fii_banks", +0.5)]},
    "MUTHOOTFIN.NS":  {"name": "Muthoot Finance",      "sector": "NBFC",     "beta": 1.2, "fno": True,  "price_approx": 2000, "cues": [("gold", +1)]},
    "JIOFIN.NS":      {"name": "Jio Financial Services","sector": "NBFC",    "beta": 1.3, "fno": True,  "price_approx": 280,  "cues": [("nasdaq", +0.3)]},

    # ── IT & TECHNOLOGY ──────────────────────────────────────────────────────
    "TCS.NS":         {"name": "TCS",                  "sector": "IT",       "beta": 0.8, "fno": True,  "price_approx": 3500, "cues": [("nasdaq", +1), ("dxy", +0.5)]},
    "INFY.NS":        {"name": "Infosys",              "sector": "IT",       "beta": 0.9, "fno": True,  "price_approx": 1500, "cues": [("nasdaq", +1), ("dxy", +0.5)]},
    "WIPRO.NS":       {"name": "Wipro",                "sector": "IT",       "beta": 0.9, "fno": True,  "price_approx": 270,  "cues": [("nasdaq", +1), ("dxy", +0.5)]},
    "HCLTECH.NS":     {"name": "HCL Technologies",     "sector": "IT",       "beta": 0.9, "fno": True,  "price_approx": 1600, "cues": [("nasdaq", +1), ("dxy", +0.5)]},
    "TECHM.NS":       {"name": "Tech Mahindra",        "sector": "IT",       "beta": 1.1, "fno": True,  "price_approx": 1500, "cues": [("nasdaq", +1), ("dxy", +0.5)]},
    "LTIM.NS":        {"name": "LTIMindtree",          "sector": "IT",       "beta": 1.1, "fno": True,  "price_approx": 5000, "cues": [("nasdaq", +1), ("dxy", +0.5)]},
    "PERSISTENT.NS":  {"name": "Persistent Systems",   "sector": "IT",       "beta": 1.2, "fno": True,  "price_approx": 5500, "cues": [("nasdaq", +1), ("dxy", +0.5)]},
    "COFORGE.NS":     {"name": "Coforge",              "sector": "IT",       "beta": 1.3, "fno": True,  "price_approx": 8000, "cues": [("nasdaq", +1), ("dxy", +0.5)]},

    # ── PHARMACEUTICALS ──────────────────────────────────────────────────────
    "SUNPHARMA.NS":   {"name": "Sun Pharma",           "sector": "Pharma",   "beta": 0.7, "fno": True,  "price_approx": 1700, "cues": [("dxy", +0.3)]},
    "DRREDDY.NS":     {"name": "Dr Reddy's",           "sector": "Pharma",   "beta": 0.8, "fno": True,  "price_approx": 1200, "cues": [("dxy", +0.3)]},
    "CIPLA.NS":       {"name": "Cipla",                "sector": "Pharma",   "beta": 0.7, "fno": True,  "price_approx": 1500, "cues": [("dxy", +0.3)]},
    "AUROPHARMA.NS":  {"name": "Aurobindo Pharma",     "sector": "Pharma",   "beta": 1.0, "fno": True,  "price_approx": 1100, "cues": [("dxy", +0.3)]},
    "LUPIN.NS":       {"name": "Lupin",                "sector": "Pharma",   "beta": 0.9, "fno": True,  "price_approx": 2100, "cues": [("dxy", +0.3)]},
    "BIOCON.NS":      {"name": "Biocon",               "sector": "Pharma",   "beta": 1.1, "fno": True,  "price_approx": 350,  "cues": [("nasdaq", +0.3)]},
    "DIVISLAB.NS":    {"name": "Divi's Laboratories",  "sector": "Pharma",   "beta": 0.8, "fno": True,  "price_approx": 5500, "cues": [("dxy", +0.3)]},

    # ── AUTO & AUTO ANCILLARIES ───────────────────────────────────────────────
    "MARUTI.NS":      {"name": "Maruti Suzuki",        "sector": "Auto",     "beta": 0.9, "fno": True,  "price_approx": 12000,"cues": [("crude", -0.3)]},
    "TATAMOTORS.NS":  {"name": "Tata Motors",          "sector": "Auto",     "beta": 1.4, "fno": True,  "price_approx": 700,  "cues": [("crude", -0.3), ("nasdaq", +0.3)]},
    "M&M.NS":         {"name": "Mahindra & Mahindra",  "sector": "Auto",     "beta": 1.0, "fno": True,  "price_approx": 2800, "cues": [("crude", -0.3)]},
    "BAJAJ-AUTO.NS":  {"name": "Bajaj Auto",           "sector": "Auto",     "beta": 0.9, "fno": True,  "price_approx": 8000, "cues": [("crude", -0.3)]},
    "HEROMOTOCO.NS":  {"name": "Hero MotoCorp",        "sector": "Auto",     "beta": 0.8, "fno": True,  "price_approx": 4200, "cues": [("crude", -0.3)]},
    "EICHERMOT.NS":   {"name": "Eicher Motors",        "sector": "Auto",     "beta": 0.9, "fno": True,  "price_approx": 5000, "cues": []},
    "TVSMOTOR.NS":    {"name": "TVS Motor",            "sector": "Auto",     "beta": 1.0, "fno": True,  "price_approx": 2400, "cues": [("crude", -0.3)]},
    "ASHOKLEY.NS":    {"name": "Ashok Leyland",        "sector": "Auto",     "beta": 1.2, "fno": True,  "price_approx": 230,  "cues": [("crude", -0.3)]},
    "MOTHERSON.NS":   {"name": "Samvardhana Motherson","sector": "Auto",     "beta": 1.5, "fno": True,  "price_approx": 150,  "cues": [("crude", -0.3)]},
    "BHARATFORG.NS":  {"name": "Bharat Forge",         "sector": "Auto",     "beta": 1.2, "fno": True,  "price_approx": 1200, "cues": []},

    # ── REAL ESTATE & INFRASTRUCTURE ─────────────────────────────────────────
    "DLF.NS":         {"name": "DLF",                  "sector": "Realty",   "beta": 1.5, "fno": True,  "price_approx": 600,  "cues": [("fii_banks", +0.5)]},
    "GODREJPROP.NS":  {"name": "Godrej Properties",    "sector": "Realty",   "beta": 1.4, "fno": True,  "price_approx": 2000, "cues": [("fii_banks", +0.5)]},
    "PRESTIGE.NS":    {"name": "Prestige Estates",     "sector": "Realty",   "beta": 1.4, "fno": True,  "price_approx": 1300, "cues": [("fii_banks", +0.5)]},
    "LODHA.NS":       {"name": "Macrotech Developers", "sector": "Realty",   "beta": 1.4, "fno": True,  "price_approx": 1200, "cues": [("fii_banks", +0.5)]},
    "NBCC.NS":        {"name": "NBCC India",           "sector": "Realty",   "beta": 1.6, "fno": True,  "price_approx": 90,   "cues": []},
    "GMRAIRPORT.NS":  {"name": "GMR Airports",         "sector": "Infra",    "beta": 1.4, "fno": True,  "price_approx": 80,   "cues": [("crude", -0.3)]},

    # ── POWER & UTILITIES ────────────────────────────────────────────────────
    "ADANIPOWER.NS":  {"name": "Adani Power",          "sector": "Power",    "beta": 1.9, "fno": True,  "price_approx": 500,  "cues": []},
    "NTPC.NS":        {"name": "NTPC",                 "sector": "Power",    "beta": 1.0, "fno": True,  "price_approx": 350,  "cues": []},
    "TATAPOWER.NS":   {"name": "Tata Power",           "sector": "Power",    "beta": 1.3, "fno": True,  "price_approx": 400,  "cues": []},
    "JSWENERGY.NS":   {"name": "JSW Energy",           "sector": "Power",    "beta": 1.4, "fno": True,  "price_approx": 650,  "cues": []},
    "REC.NS":         {"name": "REC Ltd",              "sector": "Power",    "beta": 1.5, "fno": True,  "price_approx": 500,  "cues": [("fii_banks", +0.5)]},
    "PFC.NS":         {"name": "Power Finance Corp",   "sector": "Power",    "beta": 1.4, "fno": True,  "price_approx": 450,  "cues": [("fii_banks", +0.5)]},
    "SUZLON.NS":      {"name": "Suzlon Energy",        "sector": "Power",    "beta": 1.8, "fno": True,  "price_approx": 60,   "cues": []},

    # ── TELECOM ───────────────────────────────────────────────────────────────
    "BHARTIARTL.NS":  {"name": "Bharti Airtel",        "sector": "Telecom",  "beta": 0.9, "fno": True,  "price_approx": 1700, "cues": [("dxy", -0.3)]},
    "IDEA.NS":        {"name": "Vodafone Idea",        "sector": "Telecom",  "beta": 1.8, "fno": True,  "price_approx": 10,   "cues": []},

    # ── FMCG ─────────────────────────────────────────────────────────────────
    "ITC.NS":         {"name": "ITC",                  "sector": "FMCG",     "beta": 0.7, "fno": True,  "price_approx": 430,  "cues": []},
    "HINDUNILVR.NS":  {"name": "Hindustan Unilever",   "sector": "FMCG",     "beta": 0.6, "fno": True,  "price_approx": 2300, "cues": [("crude", -0.3)]},
    "BRITANNIA.NS":   {"name": "Britannia Industries", "sector": "FMCG",     "beta": 0.7, "fno": True,  "price_approx": 5000, "cues": []},
    "DABUR.NS":       {"name": "Dabur India",          "sector": "FMCG",     "beta": 0.6, "fno": True,  "price_approx": 550,  "cues": []},
    "MARICO.NS":      {"name": "Marico",               "sector": "FMCG",     "beta": 0.6, "fno": True,  "price_approx": 650,  "cues": []},

    # ── CHEMICALS ────────────────────────────────────────────────────────────
    "SRF.NS":         {"name": "SRF",                  "sector": "Chemicals","beta": 1.2, "fno": True,  "price_approx": 2300, "cues": []},
    "DEEPAKNTR.NS":   {"name": "Deepak Nitrite",       "sector": "Chemicals","beta": 1.4, "fno": True,  "price_approx": 2200, "cues": [("crude", -0.5)]},
    "AARTIIND.NS":    {"name": "Aarti Industries",     "sector": "Chemicals","beta": 1.3, "fno": True,  "price_approx": 450,  "cues": [("crude", -0.3)]},

    # ── AVIATION & LOGISTICS ─────────────────────────────────────────────────
    "INDIGO.NS":      {"name": "IndiGo",               "sector": "Aviation", "beta": 1.2, "fno": True,  "price_approx": 4500, "cues": [("crude", -1)]},
    "IRCTC.NS":       {"name": "IRCTC",                "sector": "Logistics","beta": 1.2, "fno": True,  "price_approx": 800,  "cues": []},

    # ── ADANI GROUP ───────────────────────────────────────────────────────────
    "ADANIPORTS.NS":  {"name": "Adani Ports",          "sector": "Adani",    "beta": 1.7, "fno": True,  "price_approx": 1200, "cues": []},
    "ADANIENT.NS":    {"name": "Adani Enterprises",    "sector": "Adani",    "beta": 1.6, "fno": True,  "price_approx": 2400, "cues": [("crude", +0.3)]},
    "ADANIGREEN.NS":  {"name": "Adani Green Energy",   "sector": "Adani",    "beta": 1.5, "fno": True,  "price_approx": 1000, "cues": []},
    "AWL.NS":         {"name": "Adani Wilmar",         "sector": "Adani",    "beta": 1.4, "fno": True,  "price_approx": 300,  "cues": [("crude", +0.5)]},

    # ── CAPITAL GOODS & DEFENCE ───────────────────────────────────────────────
    "LT.NS":          {"name": "Larsen & Toubro",      "sector": "CapGoods", "beta": 1.1, "fno": True,  "price_approx": 3500, "cues": []},
    "HAL.NS":         {"name": "HAL",                  "sector": "Defence",  "beta": 1.3, "fno": True,  "price_approx": 4500, "cues": []},
    "BEL.NS":         {"name": "Bharat Electronics",   "sector": "Defence",  "beta": 1.5, "fno": True,  "price_approx": 300,  "cues": []},
    "BHEL.NS":        {"name": "BHEL",                 "sector": "CapGoods", "beta": 1.7, "fno": True,  "price_approx": 230,  "cues": []},
    "MAZDOCK.NS":     {"name": "Mazagon Dock",         "sector": "Defence",  "beta": 1.6, "fno": True,  "price_approx": 2800, "cues": []},
    "COCHINSHIP.NS":  {"name": "Cochin Shipyard",      "sector": "Defence",  "beta": 1.5, "fno": True,  "price_approx": 1800, "cues": []},

    # ── NEW-AGE / DIGITAL ─────────────────────────────────────────────────────
    "ETERNAL.NS":     {"name": "Eternal (Zomato)",     "sector": "NewAge",   "beta": 1.4, "fno": True,  "price_approx": 230,  "cues": [("nasdaq", +0.5), ("crude", -0.3)]},
    "PAYTM.NS":       {"name": "Paytm",                "sector": "NewAge",   "beta": 1.6, "fno": True,  "price_approx": 900,  "cues": [("nasdaq", +0.5)]},
    "NYKAA.NS":       {"name": "Nykaa",                "sector": "NewAge",   "beta": 1.4, "fno": True,  "price_approx": 170,  "cues": [("nasdaq", +0.5)]},
    "DELHIVERY.NS":   {"name": "Delhivery",            "sector": "NewAge",   "beta": 1.3, "fno": True,  "price_approx": 340,  "cues": [("crude", -0.3)]},

    # ── ADDITIONAL HIGH-BETA ──────────────────────────────────────────────────
    "COALINDIA.NS":   {"name": "Coal India",           "sector": "Mining",   "beta": 1.1, "fno": True,  "price_approx": 390,  "cues": []},
    "IRFC.NS":        {"name": "IRFC",                 "sector": "CapGoods", "beta": 1.5, "fno": True,  "price_approx": 160,  "cues": []},
    "DIXON.NS":       {"name": "Dixon Technologies",   "sector": "Electronics","beta":1.3, "fno": True,  "price_approx": 15000,"cues": [("nasdaq", +0.3)]},
    "KPITTECH.NS":    {"name": "KPIT Technologies",    "sector": "Auto IT",  "beta": 1.4, "fno": True,  "price_approx": 1400, "cues": [("nasdaq", +0.5)]},
    "TITAN.NS":       {"name": "Titan Company",        "sector": "Consumer", "beta": 1.1, "fno": True,  "price_approx": 3300, "cues": [("gold", +0.7)]},
    "TATACONSUM.NS":  {"name": "Tata Consumer",        "sector": "FMCG",     "beta": 0.9, "fno": True,  "price_approx": 1000, "cues": []},
    "TATACHEM.NS":    {"name": "Tata Chemicals",       "sector": "Chemicals","beta": 1.3, "fno": True,  "price_approx": 1000, "cues": []},
    "ZYDUSLIFE.NS":   {"name": "Zydus Lifesciences",   "sector": "Pharma",   "beta": 1.0, "fno": True,  "price_approx": 900,  "cues": [("dxy", +0.3)]},
    "INDUSTOWER.NS":  {"name": "Indus Towers",         "sector": "Telecom",  "beta": 1.1, "fno": True,  "price_approx": 350,  "cues": []},
    "TATAELXSI.NS":   {"name": "Tata Elxsi",           "sector": "IT",       "beta": 1.2, "fno": True,  "price_approx": 6000, "cues": [("nasdaq", +0.5)]},
    "M&MFIN.NS":      {"name": "M&M Financial Services","sector":"NBFC",     "beta": 1.4, "fno": True,  "price_approx": 300,  "cues": []},
    "OBEROIRLTY.NS":  {"name": "Oberoi Realty",        "sector": "Realty",   "beta": 1.2, "fno": True,  "price_approx": 1700, "cues": [("fii_banks", +0.5)]},
}

# ── GLOBAL CUE TICKERS ────────────────────────────────────────────────────────
CUE_TICKERS = {
    "crude":    "BZ=F",       # Brent Crude Futures
    "nasdaq":   "^IXIC",      # Nasdaq Composite
    "sp500":    "^GSPC",      # S&P 500
    "dxy":      "DX-Y.NYB",   # US Dollar Index
    "gold":     "GC=F",       # Gold Futures
    "silver":   "SI=F",       # Silver Futures
    "aluminum": "ALI=F",      # Aluminum Futures (LME proxy)
    "copper":   "HG=F",       # Copper Futures
    "vix":      "^VIX",       # CBOE VIX (proxy for India VIX trend)
    "india_vix":"^INDIAVIX",  # India VIX
    "nifty":    "^NSEI",      # Nifty 50
    "gift_nifty":"NIFTY.NS",  # GIFT Nifty proxy
}

# Derived cues (no direct yfinance ticker — scored from proxies or set to 0)
# "steel"   → proxy: steel ETF SLX or just crude/iron_ore sentiment
# "iron_ore"→ proxy: vale ADR (VALE) or china PMI
# "zinc"    → proxy: VEDL movement or LME zinc ETF
# "fii_banks" → from NSE FII/DII API

# ============================================================================
# DATA FETCH
# ============================================================================

def fetch_cue_change(ticker: str, period: str = "2d") -> float:
    """Fetch overnight % change for a global cue. Returns 0.0 on failure."""
    try:
        df = yf.download(ticker, period=period, interval="1d", progress=False)
        if df is None or len(df) < 2:
            return 0.0
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        closes = df['close'].dropna()
        if len(closes) < 2:
            return 0.0
        pct = (float(closes.iloc[-1]) - float(closes.iloc[-2])) / float(closes.iloc[-2]) * 100
        return round(pct, 2)
    except Exception:
        return 0.0

def fetch_india_vix() -> float:
    """Fetch India VIX current level."""
    try:
        df = yf.download("^INDIAVIX", period="1d", interval="1m", progress=False)
        if df is None or len(df) == 0:
            return 15.0  # Default neutral
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        return round(float(df['close'].iloc[-1]), 2)
    except Exception:
        return 15.0

def fetch_gift_nifty_gap() -> tuple[float, float]:
    """
    Estimate GIFT Nifty gap vs previous Nifty close.
    Returns (gap_pts, gap_pct).
    Uses Nifty futures as proxy.
    """
    try:
        nifty = yf.download("^NSEI", period="5d", interval="1d", progress=False)
        if nifty is None or len(nifty) < 2:
            return 0.0, 0.0
        if isinstance(nifty.columns, pd.MultiIndex):
            nifty.columns = nifty.columns.get_level_values(0)
        nifty.columns = [c.lower() for c in nifty.columns]
        prev_close = float(nifty['close'].iloc[-2])

        # Get current Nifty intraday if market open, else use last close
        nifty_1m = yf.download("^NSEI", period="1d", interval="1m", progress=False)
        if nifty_1m is not None and len(nifty_1m) > 0:
            if isinstance(nifty_1m.columns, pd.MultiIndex):
                nifty_1m.columns = nifty_1m.columns.get_level_values(0)
            nifty_1m.columns = [c.lower() for c in nifty_1m.columns]
            current = float(nifty_1m['close'].iloc[-1])
        else:
            current = float(nifty['close'].iloc[-1])

        gap_pts = round(current - prev_close, 2)
        gap_pct = round(gap_pts / prev_close * 100, 2)
        return gap_pts, gap_pct
    except Exception:
        return 0.0, 0.0

def fetch_fii_dii() -> dict:
    """Fetch FII/DII net flow from NSE API (previous day)."""
    result = {"fii_net": 0.0, "dii_net": 0.0, "status": "unavailable"}
    try:
        session = requests.Session()
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Accept-Language": "en-US,en;q=0.9",
            "Accept-Encoding": "gzip, deflate, br",
            "Referer": "https://www.nseindia.com/",
        }
        session.get("https://www.nseindia.com", headers=headers, timeout=5)
        session.get("https://www.nseindia.com/market-data/live-equity-market", headers=headers, timeout=5)

        url = "https://www.nseindia.com/api/fiidiiTradeReact"
        resp = session.get(url, headers=headers, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            for row in data:
                cat = row.get("category", "")
                if "FII" in cat or "FPI" in cat:
                    result["fii_net"] = round(float(str(row.get("netTurnover", 0)).replace(",", "")), 2)
                elif "DII" in cat:
                    result["dii_net"] = round(float(str(row.get("netTurnover", 0)).replace(",", "")), 2)
            result["status"] = "live"
    except Exception:
        pass
    return result

def fetch_nifty_prev_day_change() -> float:
    """Previous day Nifty % change — for trend filter."""
    try:
        df = yf.download("^NSEI", period="5d", interval="1d", progress=False)
        if df is None or len(df) < 3:
            return 0.0
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        closes = df['close'].dropna()
        pct = (float(closes.iloc[-2]) - float(closes.iloc[-3])) / float(closes.iloc[-3]) * 100
        return round(pct, 2)
    except Exception:
        return 0.0

# ============================================================================
# SCORING ENGINE
# ============================================================================

def score_stock(symbol: str, meta: dict, cue_values: dict) -> dict:
    """
    Score a stock based on global cue alignment.
    Returns score (0-5), direction (LONG/SHORT/NEUTRAL), reasons list.
    """
    raw_score = 0.0
    reasons = []
    direction_votes = 0.0  # positive = LONG, negative = SHORT

    for (cue_name, cue_direction) in meta["cues"]:
        cue_pct = cue_values.get(cue_name, 0.0)

        # Only score if cue moved meaningfully
        if abs(cue_pct) < 0.5:
            continue

        # Score magnitude (0.5% move = 1 point, 2%+ = 2 points, 4%+ = 3 points)
        if abs(cue_pct) >= 4.0:
            magnitude = 3.0
        elif abs(cue_pct) >= 2.0:
            magnitude = 2.0
        else:
            magnitude = 1.0

        # Apply weight and direction
        effective_move = cue_pct * cue_direction  # positive = stock goes up
        contribution = magnitude * abs(cue_direction)

        if effective_move > 0:
            raw_score += contribution
            direction_votes += contribution
            reasons.append(f"{cue_name.upper()} {cue_pct:+.1f}% → LONG ({contribution:.0f}pt)")
        else:
            raw_score += contribution
            direction_votes -= contribution
            reasons.append(f"{cue_name.upper()} {cue_pct:+.1f}% → SHORT ({contribution:.0f}pt)")

    # Add beta multiplier
    raw_score *= meta["beta"]

    # Cap at 5 stars
    stars = min(5, round(raw_score))

    if direction_votes > 0:
        direction = "LONG"
    elif direction_votes < 0:
        direction = "SHORT"
    else:
        direction = "NEUTRAL"

    return {
        "symbol":    symbol.replace(".NS", ""),
        "name":      meta["name"],
        "sector":    meta["sector"],
        "beta":      meta["beta"],
        "score":     stars,
        "direction": direction,
        "reasons":   reasons,
    }

def stars(n: int) -> str:
    return "★" * n + "☆" * (5 - n)

# ============================================================================
# DAY / SESSION FILTERS
# ============================================================================

def get_day_rating(today: datetime, vix: float) -> tuple[str, str]:
    """Return (rating, advice) for today."""
    dow = today.weekday()  # 0=Mon, 4=Fri
    if dow == 3:  # Thursday
        return "⛔ SKIP", "Expiry day — theta decay destroys options, avoid ORB"
    if dow == 2:  # Wednesday
        return "⚠️  CAUTION", "Day before expiry — reduce size by 50%"
    if dow == 4:  # Friday
        return "⚠️  CAUTION", "Friday — lower volume, wider spreads, reduce size"
    if vix < 12:
        return "⚠️  LOW VOL", "VIX < 12 — ranges too narrow, high whipsaw risk"
    if vix > 30:
        return "⚠️  HIGH VOL", "VIX > 30 — use 30-min range, tighten stops"
    return "✅  GOOD",   "Normal trading day"

def get_range_mode(vix: float) -> str:
    if vix >= 20:
        return "30-min (9:15–9:45)"
    return "15-min (9:15–9:30)"

def get_nifty_signal(gift_gap_pts: float, prev_day_pct: float, vix: float) -> dict:
    """Determine Nifty options signal for the day."""
    if gift_gap_pts > 50:
        direction = "LONG"
        signal = f"GIFT Nifty +{gift_gap_pts:.0f}pts → bullish open"
    elif gift_gap_pts < -50:
        direction = "SHORT"
        signal = f"GIFT Nifty {gift_gap_pts:.0f}pts → bearish open"
    else:
        direction = "NEUTRAL"
        signal = f"GIFT Nifty {gift_gap_pts:+.0f}pts → no clear direction"

    if abs(prev_day_pct) < 0.5:
        note = "⚠️  Prev day sideways — ORB less reliable today"
    elif prev_day_pct > 0:
        note = f"Prev day +{prev_day_pct:.1f}% — bullish trend"
    else:
        note = f"Prev day {prev_day_pct:.1f}% — bearish trend"

    return {"direction": direction, "signal": signal, "note": note}

# ============================================================================
# MAIN SCAN
# ============================================================================

def run():
    now   = datetime.now()
    today = now.strftime("%d %b %Y")
    dow   = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][now.weekday()]

    print("\n" + "═" * 72)
    print(f"  ORB PRE-MARKET SCAN  |  {today}  |  {dow}")
    print("═" * 72)
    print("  Fetching global data...")

    # ── FETCH ALL CUES ────────────────────────────────────────────────────────
    crude_pct    = fetch_cue_change("BZ=F")
    nasdaq_pct   = fetch_cue_change("^IXIC")
    sp500_pct    = fetch_cue_change("^GSPC")
    dxy_pct      = fetch_cue_change("DX-Y.NYB")
    gold_pct     = fetch_cue_change("GC=F")
    silver_pct   = fetch_cue_change("SI=F")
    aluminum_pct = fetch_cue_change("ALI=F")
    copper_pct   = fetch_cue_change("HG=F")
    vix_level    = fetch_india_vix()
    gift_gap_pts, gift_gap_pct = fetch_gift_nifty_gap()
    fii_data     = fetch_fii_dii()
    prev_nifty   = fetch_nifty_prev_day_change()

    # Derived cues (proxies)
    steel_pct    = (copper_pct * 0.3 + crude_pct * 0.1)  # rough proxy
    iron_ore_pct = steel_pct * 0.8
    zinc_pct     = aluminum_pct * 0.7  # LME zinc often moves with aluminum
    fii_banks    = 1.0 if fii_data["fii_net"] > 1000 else (-1.0 if fii_data["fii_net"] < -1000 else 0.0)

    cue_values = {
        "crude":      crude_pct,
        "nasdaq":     nasdaq_pct,
        "sp500":      sp500_pct,
        "dxy":        dxy_pct,
        "gold":       gold_pct,
        "silver":     silver_pct,
        "aluminum":   aluminum_pct,
        "copper":     copper_pct,
        "steel":      steel_pct,
        "iron_ore":   iron_ore_pct,
        "zinc":       zinc_pct,
        "fii_banks":  fii_data["fii_net"] / 3000 * 2,  # normalise to ~2% scale
        "china_pmi":  0.0,  # no live source, leave neutral
    }

    # ── GLOBAL CUES DISPLAY ───────────────────────────────────────────────────
    def arrow(v):
        return "▲" if v > 0 else ("▼" if v < 0 else "─")

    print("\n─" * 72)
    print("  GLOBAL CUES (overnight % change)")
    print("─" * 72)
    print(f"  {'Brent Crude':<22}: {arrow(crude_pct)} {crude_pct:+.2f}%"
          + ("  ← OMC LONG setup" if crude_pct < -1.5 else ("  ← OMC SHORT setup" if crude_pct > 1.5 else "")))
    print(f"  {'Nasdaq':<22}: {arrow(nasdaq_pct)} {nasdaq_pct:+.2f}%"
          + ("  ← IT LONG setup" if nasdaq_pct > 1.0 else ("  ← IT SHORT setup" if nasdaq_pct < -1.0 else "")))
    print(f"  {'S&P 500':<22}: {arrow(sp500_pct)} {sp500_pct:+.2f}%")
    print(f"  {'DXY (USD Index)':<22}: {arrow(dxy_pct)} {dxy_pct:+.2f}%"
          + ("  ← IT margin +ve" if dxy_pct > 0.3 else ("  ← Metals +ve" if dxy_pct < -0.3 else "")))
    print(f"  {'Gold':<22}: {arrow(gold_pct)} {gold_pct:+.2f}%")
    print(f"  {'Aluminum (LME)':<22}: {arrow(aluminum_pct)} {aluminum_pct:+.2f}%"
          + ("  ← HINDALCO/NALCO LONG" if aluminum_pct > 1.0 else ""))
    print(f"  {'Copper (COMEX)':<22}: {arrow(copper_pct)} {copper_pct:+.2f}%"
          + ("  ← VEDL/HINDALCO LONG" if copper_pct > 1.0 else ""))
    print(f"  {'GIFT Nifty Gap':<22}: {arrow(gift_gap_pts)} {gift_gap_pts:+.0f} pts ({gift_gap_pct:+.2f}%)")
    print(f"  {'India VIX':<22}: {vix_level:.1f}"
          + ("  ⚠️  LOW — narrow ranges" if vix_level < 12 else ("  ⚠️  HIGH — use 30-min range" if vix_level > 25 else "  ✅ Normal")))
    print(f"  {'Prev Day Nifty':<22}: {arrow(prev_nifty)} {prev_nifty:+.2f}%")

    # ── FII/DII ───────────────────────────────────────────────────────────────
    print(f"\n  FII/DII (prev day) [{fii_data['status']}]")
    fii_str = f"₹{fii_data['fii_net']:+,.0f} Cr" if fii_data['fii_net'] != 0 else "N/A"
    dii_str = f"₹{fii_data['dii_net']:+,.0f} Cr" if fii_data['dii_net'] != 0 else "N/A"
    print(f"  {'FII Net':<22}: {fii_str}")
    print(f"  {'DII Net':<22}: {dii_str}")

    # ── DAY RATING ────────────────────────────────────────────────────────────
    day_rating, day_advice = get_day_rating(now, vix_level)
    range_mode = get_range_mode(vix_level)
    print(f"\n  Day Rating   : {day_rating}")
    print(f"  Advice       : {day_advice}")
    print(f"  ORB Range    : {range_mode}")

    # ── SCORE ALL STOCKS ──────────────────────────────────────────────────────
    scored = []
    for symbol, meta in STOCK_UNIVERSE.items():
        result = score_stock(symbol, meta, cue_values)
        if result["score"] > 0 and result["direction"] != "NEUTRAL":
            scored.append(result)

    # Sort: score desc, then beta desc
    scored.sort(key=lambda x: (x["score"], x["beta"]), reverse=True)

    # ── EQUITY WATCHLIST ──────────────────────────────────────────────────────
    print("\n" + "─" * 72)
    print("  TODAY'S EQUITY WATCHLIST (ranked by signal strength)")
    print("─" * 72)

    if not scored:
        print("  ⚪ No strong signals today — consider skipping equity ORB")
    else:
        print(f"  {'#':<4} {'Stock':<14} {'Dir':<7} {'Score':<8} {'Sector':<12} Reason")
        print(f"  {'─'*4} {'─'*14} {'─'*7} {'─'*8} {'─'*12} {'─'*30}")
        for i, s in enumerate(scored[:10], 1):
            reason_short = s["reasons"][0] if s["reasons"] else ""
            print(f"  {i:<4} {s['symbol']:<14} {s['direction']:<7} {stars(s['score']):<8} {s['sector']:<12} {reason_short}")

    # ── TOP 5 FOR TRADING ─────────────────────────────────────────────────────
    top5 = scored[:5]
    print("\n" + "─" * 72)
    print("  TOP 5 STOCKS TO TRADE TODAY")
    print("─" * 72)

    if not top5:
        print("  ⚪ No strong ORB candidates today")
    else:
        for s in top5:
            print(f"\n  {s['direction']} {s['symbol']} {stars(s['score'])}")
            for r in s["reasons"]:
                print(f"    • {r}")

    # ── NIFTY OPTIONS SIGNAL ──────────────────────────────────────────────────
    nifty_sig = get_nifty_signal(gift_gap_pts, prev_nifty, vix_level)
    print("\n" + "─" * 72)
    print("  NIFTY OPTIONS SIGNAL")
    print("─" * 72)
    print(f"  Direction   : {nifty_sig['direction']}")
    print(f"  Reason      : {nifty_sig['signal']}")
    print(f"  Trend Note  : {nifty_sig['note']}")
    print(f"  Range Mode  : {range_mode}")
    if vix_level < 12:
        print(f"  ⛔ VIX {vix_level:.1f} < 12 — SKIP options ORB today (range too narrow)")
    elif abs(prev_nifty) < 0.5:
        print(f"  ⚠️  Sideways prev day — ORB on Nifty less reliable, prefer stocks")

    # ── SECTORS TO WATCH / AVOID ──────────────────────────────────────────────
    print("\n" + "─" * 72)
    print("  SECTOR SUMMARY")
    print("─" * 72)
    sector_scores: dict[str, list] = {}
    for s in scored:
        sector_scores.setdefault(s["sector"], []).append(s)

    if sector_scores:
        for sector, stocks in sorted(sector_scores.items(), key=lambda x: -max(s["score"] for s in x[1])):
            best = max(stocks, key=lambda x: x["score"])
            names = ", ".join(s["symbol"] for s in stocks[:4])
            print(f"  {sector:<14}: {best['direction']:<6} {stars(best['score'])}  ({names})")
    else:
        print("  No sectors with strong signals today")

    print("\n" + "═" * 72)
    print("  Run orb_equity_trader.py to start ORB monitoring at 9:15 AM")
    print("  Run orb_options_paper_trader.py for Nifty options ORB")
    print("═" * 72 + "\n")

    # Return top5 for downstream use
    return {
        "top5":        top5,
        "nifty_signal": nifty_sig,
        "vix":         vix_level,
        "gift_gap":    gift_gap_pts,
        "day_rating":  day_rating,
        "range_mode":  range_mode,
        "cue_values":  cue_values,
    }

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    run()
