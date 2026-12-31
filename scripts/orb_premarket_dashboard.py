#!/usr/bin/env python3
"""
ORB Pre-Market Dashboard
========================
Runs every morning before 9:15 AM to give you:

1. GLOBAL MARKET BIAS     — Dow, Nasdaq, SGX Nifty direction
2. OPTIONS OI ANALYSIS    — Where big players are positioned (Call/Put walls)
3. KEY LEVELS             — Previous day high/low, weekly levels
4. PCR RATIO              — Put-Call Ratio (fear/greed indicator)
5. TRADE DECISION         — LONG / SHORT / SKIP with confidence score

Usage:
    python3 scripts/orb_premarket_dashboard.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import requests
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# HEADERS (required to access NSE)
# ─────────────────────────────────────────────
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": "https://www.nseindia.com/",
}

# ─────────────────────────────────────────────
# 1. GLOBAL MARKETS
# ─────────────────────────────────────────────

def fetch_global_markets():
    """Fetch previous close of major global indices."""
    print("\n" + "="*70)
    print("1. GLOBAL MARKET SIGNALS")
    print("="*70)

    indices = {
        "S&P 500"  : "^GSPC",
        "Nasdaq"   : "^IXIC",
        "Dow Jones": "^DJI",
        "Nikkei"   : "^N225",
        "Hang Seng": "^HSI",
        "FTSE 100" : "^FTSE",
        "VIX (Fear)": "^VIX",
    }

    results = {}
    bullish = 0
    bearish = 0

    for name, symbol in indices.items():
        try:
            df = yf.download(symbol, period="3d", interval="1d", progress=False)
            if df is None or len(df) < 2:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df.columns = [c.lower() for c in df.columns]

            prev_close = float(df['close'].iloc[-2])
            last_close = float(df['close'].iloc[-1])
            chg_pct    = ((last_close - prev_close) / prev_close) * 100

            if name == "VIX (Fear)":
                signal = "HIGH FEAR ⚠️" if last_close > 20 else ("MODERATE" if last_close > 15 else "LOW FEAR ✅")
            else:
                signal = "BULLISH ✅" if chg_pct > 0.2 else ("BEARISH ❌" if chg_pct < -0.2 else "NEUTRAL ➡️")
                if chg_pct > 0.2: bullish += 1
                elif chg_pct < -0.2: bearish += 1

            results[name] = {'close': last_close, 'chg_pct': chg_pct, 'signal': signal}
            print(f"  {name:<18} {last_close:>10.2f}  {chg_pct:>+7.2f}%  {signal}")

        except Exception as e:
            print(f"  {name:<18}  ERROR: {str(e)[:30]}")

    # Global bias
    total = bullish + bearish
    if total == 0:
        global_bias = "NEUTRAL"
    elif bullish > bearish * 1.5:
        global_bias = "BULLISH"
    elif bearish > bullish * 1.5:
        global_bias = "BEARISH"
    else:
        global_bias = "MIXED"

    print(f"\n  Bullish: {bullish} | Bearish: {bearish}")
    print(f"  ➤ GLOBAL BIAS: {global_bias}")

    return {'results': results, 'bias': global_bias, 'bullish': bullish, 'bearish': bearish}


# ─────────────────────────────────────────────
# 2. PREVIOUS DAY NIFTY LEVELS
# ─────────────────────────────────────────────

def fetch_key_levels():
    """Previous day and weekly Nifty levels."""
    print("\n" + "="*70)
    print("2. KEY NIFTY LEVELS")
    print("="*70)

    try:
        df = yf.download("^NSEI", period="10d", interval="1d", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]

        prev_open  = float(df['open'].iloc[-2])
        prev_high  = float(df['high'].iloc[-2])
        prev_low   = float(df['low'].iloc[-2])
        prev_close = float(df['close'].iloc[-2])
        last_close = float(df['close'].iloc[-1])

        # Weekly high/low (last 5 days)
        week_high = float(df['high'].tail(5).max())
        week_low  = float(df['low'].tail(5).min())

        # Trend
        day_chg = ((last_close - prev_close) / prev_close) * 100
        if day_chg > 0.5:
            trend = "UPTREND ✅"
            trend_bias = "LONG"
        elif day_chg < -0.5:
            trend = "DOWNTREND ❌"
            trend_bias = "SHORT"
        else:
            trend = "SIDEWAYS ➡️"
            trend_bias = "BOTH"

        print(f"  Previous Day Open  : {prev_open:,.2f}")
        print(f"  Previous Day High  : {prev_high:,.2f}  ← RESISTANCE")
        print(f"  Previous Day Low   : {prev_low:,.2f}  ← SUPPORT")
        print(f"  Previous Day Close : {prev_close:,.2f}")
        print(f"  Last Close         : {last_close:,.2f}  ({day_chg:+.2f}%)")
        print(f"\n  Weekly High        : {week_high:,.2f}  ← STRONG RESISTANCE")
        print(f"  Weekly Low         : {week_low:,.2f}  ← STRONG SUPPORT")
        print(f"\n  ➤ TREND: {trend}  →  BIAS: {trend_bias}")

        return {
            'prev_high': prev_high,
            'prev_low': prev_low,
            'prev_close': prev_close,
            'last_close': last_close,
            'week_high': week_high,
            'week_low': week_low,
            'trend': trend,
            'trend_bias': trend_bias,
            'day_chg': day_chg
        }

    except Exception as e:
        print(f"  ERROR: {e}")
        return None


# ─────────────────────────────────────────────
# 3. OPTIONS OI ANALYSIS (NSE)
# ─────────────────────────────────────────────

def fetch_options_oi():
    """
    Fetch Nifty options chain from NSE.
    Identify Call/Put walls (max OI strikes = where big players sit).
    """
    print("\n" + "="*70)
    print("3. OPTIONS OPEN INTEREST (WHERE BIG PLAYERS ARE)")
    print("="*70)

    try:
        session = requests.Session()

        # First hit the NSE homepage to get cookies
        session.get("https://www.nseindia.com", headers=NSE_HEADERS, timeout=10)
        session.get("https://www.nseindia.com/market-data/live-equity-market", headers=NSE_HEADERS, timeout=10)

        # Now fetch options chain
        url = "https://www.nseindia.com/api/option-chain-indices?symbol=NIFTY"
        resp = session.get(url, headers=NSE_HEADERS, timeout=15)

        if resp.status_code != 200:
            print(f"  NSE API returned {resp.status_code} — trying fallback...")
            return fetch_options_oi_fallback()

        data = resp.json()
        records = data['records']['data']
        spot_price = float(data['records']['underlyingValue'])
        expiry_dates = data['records']['expiryDates']
        nearest_expiry = expiry_dates[0]

        print(f"  Spot Price      : {spot_price:,.2f}")
        print(f"  Nearest Expiry  : {nearest_expiry}")

        # Filter for nearest expiry
        calls = {}
        puts  = {}

        for record in records:
            if record.get('expiryDate') != nearest_expiry:
                continue
            strike = record['strikePrice']

            if 'CE' in record:
                calls[strike] = {
                    'oi'        : record['CE'].get('openInterest', 0),
                    'chng_oi'   : record['CE'].get('changeinOpenInterest', 0),
                    'ltp'       : record['CE'].get('lastPrice', 0),
                    'volume'    : record['CE'].get('totalTradedVolume', 0),
                    'iv'        : record['CE'].get('impliedVolatility', 0),
                }
            if 'PE' in record:
                puts[strike] = {
                    'oi'        : record['PE'].get('openInterest', 0),
                    'chng_oi'   : record['PE'].get('changeinOpenInterest', 0),
                    'ltp'       : record['PE'].get('lastPrice', 0),
                    'volume'    : record['PE'].get('totalTradedVolume', 0),
                    'iv'        : record['PE'].get('impliedVolatility', 0),
                }

        if not calls or not puts:
            print("  No options data found")
            return None

        # Find ATM strike (nearest to spot)
        all_strikes = sorted(calls.keys())
        atm_strike = min(all_strikes, key=lambda x: abs(x - spot_price))

        # Get strikes within ±500 pts of spot
        nearby_strikes = [s for s in all_strikes if abs(s - spot_price) <= 500]

        # Max Call OI = RESISTANCE (writers don't want price to go above this)
        max_call_oi_strike = max(calls, key=lambda s: calls[s]['oi'] if s in [x for x in nearby_strikes] else 0)
        max_put_oi_strike  = max(puts,  key=lambda s: puts[s]['oi']  if s in [x for x in nearby_strikes] else 0)

        # Total OI for PCR
        total_call_oi = sum(calls[s]['oi'] for s in nearby_strikes if s in calls)
        total_put_oi  = sum(puts[s]['oi']  for s in nearby_strikes if s in puts)
        pcr = total_put_oi / total_call_oi if total_call_oi > 0 else 0

        # PCR interpretation
        if pcr > 1.3:
            pcr_signal = "BULLISH ✅ (high put writing = support below)"
        elif pcr < 0.7:
            pcr_signal = "BEARISH ❌ (high call writing = resistance above)"
        else:
            pcr_signal = "NEUTRAL ➡️ (balanced)"

        print(f"\n  ATM Strike      : {atm_strike:,}")
        print(f"\n  MAX CALL OI     : {max_call_oi_strike:,}  ← STRONG RESISTANCE (sellers here)")
        print(f"  Call OI there   : {calls[max_call_oi_strike]['oi']:,} contracts")
        print(f"  Call IV         : {calls[max_call_oi_strike]['iv']:.1f}%")

        print(f"\n  MAX PUT OI      : {max_put_oi_strike:,}   ← STRONG SUPPORT (buyers here)")
        print(f"  Put OI there    : {puts[max_put_oi_strike]['oi']:,} contracts")
        print(f"  Put IV          : {puts[max_put_oi_strike]['iv']:.1f}%")

        print(f"\n  Total Call OI   : {total_call_oi:,}")
        print(f"  Total Put OI    : {total_put_oi:,}")
        print(f"  PCR Ratio       : {pcr:.2f}")
        print(f"  ➤ PCR SIGNAL    : {pcr_signal}")

        # Top 5 Call and Put strikes by OI
        print(f"\n  TOP CALL STRIKES (Resistance levels):")
        top_calls = sorted([(s, calls[s]['oi']) for s in nearby_strikes if s in calls],
                           key=lambda x: x[1], reverse=True)[:5]
        for strike, oi in top_calls:
            dist = strike - spot_price
            print(f"    {strike:,}  OI: {oi:,}  ({dist:+.0f} pts from spot)")

        print(f"\n  TOP PUT STRIKES (Support levels):")
        top_puts = sorted([(s, puts[s]['oi']) for s in nearby_strikes if s in puts],
                          key=lambda x: x[1], reverse=True)[:5]
        for strike, oi in top_puts:
            dist = strike - spot_price
            print(f"    {strike:,}  OI: {oi:,}  ({dist:+.0f} pts from spot)")

        # OI-based bias
        if max_call_oi_strike > spot_price and max_put_oi_strike < spot_price:
            oi_bias = "RANGE BOUND"
            oi_range = f"{max_put_oi_strike} - {max_call_oi_strike}"
            print(f"\n  ➤ OI BIAS: {oi_bias}  (price trapped between {oi_range})")
        elif max_call_oi_strike < spot_price:
            oi_bias = "BEARISH"
            print(f"\n  ➤ OI BIAS: BEARISH (call wall below spot = resistance below)")
        else:
            oi_bias = "BULLISH"
            print(f"\n  ➤ OI BIAS: BULLISH (put wall above spot = support below)")

        return {
            'spot': spot_price,
            'atm': atm_strike,
            'call_wall': max_call_oi_strike,
            'put_wall': max_put_oi_strike,
            'pcr': pcr,
            'pcr_signal': pcr_signal,
            'oi_bias': oi_bias,
            'top_calls': top_calls,
            'top_puts': top_puts,
            'total_call_oi': total_call_oi,
            'total_put_oi': total_put_oi,
        }

    except Exception as e:
        print(f"  ERROR fetching NSE options: {e}")
        return fetch_options_oi_fallback()


def fetch_options_oi_fallback():
    """Fallback: estimate OI levels from yfinance options if NSE fails."""
    print("  Using yfinance fallback for options data...")
    try:
        nifty = yf.Ticker("^NSEI")
        df = yf.download("^NSEI", period="2d", interval="1d", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.columns = [c.lower() for c in df.columns]
        spot = float(df['close'].iloc[-1])

        # Round to nearest 100 for ATM
        atm = round(spot / 100) * 100
        call_wall = atm + 200
        put_wall  = atm - 200

        print(f"  Spot (estimated) : {spot:,.2f}")
        print(f"  ATM Strike       : {atm:,}")
        print(f"  Call Wall (est.) : {call_wall:,}  ← Resistance")
        print(f"  Put Wall  (est.) : {put_wall:,}   ← Support")
        print(f"  NOTE: Using estimated levels (NSE API unavailable)")

        return {
            'spot': spot,
            'atm': atm,
            'call_wall': call_wall,
            'put_wall': put_wall,
            'pcr': 1.0,
            'pcr_signal': "NEUTRAL (estimated)",
            'oi_bias': "NEUTRAL",
            'top_calls': [(call_wall, 0), (call_wall+100, 0)],
            'top_puts':  [(put_wall, 0), (put_wall-100, 0)],
            'total_call_oi': 0,
            'total_put_oi': 0,
        }
    except Exception as e:
        print(f"  Fallback also failed: {e}")
        return None


# ─────────────────────────────────────────────
# 4. FII/DII FLOW
# ─────────────────────────────────────────────

def fetch_fii_dii():
    """Fetch FII/DII activity from NSE."""
    print("\n" + "="*70)
    print("4. FII/DII FLOW (INSTITUTIONAL MONEY)")
    print("="*70)

    try:
        session = requests.Session()
        session.get("https://www.nseindia.com", headers=NSE_HEADERS, timeout=10)

        url = "https://www.nseindia.com/api/fiidiiTradeReact"
        resp = session.get(url, headers=NSE_HEADERS, timeout=15)

        if resp.status_code != 200:
            print(f"  NSE API returned {resp.status_code}")
            return None

        data = resp.json()

        # Last 3 days
        recent = data[:3] if len(data) >= 3 else data

        fii_net_total = 0
        dii_net_total = 0

        for day in recent:
            date    = day.get('date', 'N/A')
            fii_net = float(day.get('fiiDii', [{}])[0].get('netVal', 0)) if day.get('fiiDii') else 0
            dii_net = float(day.get('fiiDii', [{}])[1].get('netVal', 0)) if len(day.get('fiiDii', [])) > 1 else 0
            fii_net_total += fii_net
            dii_net_total += dii_net

            fii_sign = "BUY ✅" if fii_net > 0 else "SELL ❌"
            dii_sign = "BUY ✅" if dii_net > 0 else "SELL ❌"
            print(f"  {date}  FII: ₹{fii_net:+,.0f}cr {fii_sign}  |  DII: ₹{dii_net:+,.0f}cr {dii_sign}")

        combined = fii_net_total + dii_net_total
        if fii_net_total > 0 and dii_net_total > 0:
            flow_bias = "STRONG BULLISH ✅✅"
        elif fii_net_total > 0 or dii_net_total > 0:
            flow_bias = "MILD BULLISH ✅"
        elif fii_net_total < 0 and dii_net_total < 0:
            flow_bias = "STRONG BEARISH ❌❌"
        elif fii_net_total < 0 or dii_net_total < 0:
            flow_bias = "MILD BEARISH ❌"
        else:
            flow_bias = "NEUTRAL ➡️"

        print(f"\n  3-Day FII Net : ₹{fii_net_total:+,.0f}cr")
        print(f"  3-Day DII Net : ₹{dii_net_total:+,.0f}cr")
        print(f"  ➤ FLOW BIAS   : {flow_bias}")

        return {
            'fii_net': fii_net_total,
            'dii_net': dii_net_total,
            'combined': combined,
            'bias': flow_bias
        }

    except Exception as e:
        print(f"  ERROR: {e}")
        return None


# ─────────────────────────────────────────────
# 5. FINAL TRADE DECISION
# ─────────────────────────────────────────────

def make_trade_decision(global_data, levels, oi_data, fii_data):
    """
    Combine all signals to decide: LONG / SHORT / SKIP
    and set ORB entry levels.
    """
    print("\n" + "="*70)
    print("5. TRADE DECISION FOR TODAY")
    print("="*70)

    long_score  = 0
    short_score = 0
    reasons     = []

    # Global markets
    if global_data:
        if global_data['bias'] == 'BULLISH':
            long_score += 2
            reasons.append("Global markets BULLISH (+2 LONG)")
        elif global_data['bias'] == 'BEARISH':
            short_score += 2
            reasons.append("Global markets BEARISH (+2 SHORT)")
        else:
            reasons.append("Global markets MIXED (0)")

    # Previous day trend
    if levels:
        if levels['trend_bias'] == 'LONG':
            long_score += 2
            reasons.append(f"Previous day uptrend {levels['day_chg']:+.2f}% (+2 LONG)")
        elif levels['trend_bias'] == 'SHORT':
            short_score += 2
            reasons.append(f"Previous day downtrend {levels['day_chg']:+.2f}% (+2 SHORT)")
        else:
            reasons.append("Previous day sideways (0)")

    # OI analysis
    if oi_data:
        if oi_data['oi_bias'] == 'BULLISH':
            long_score += 2
            reasons.append("OI bias BULLISH — Put wall below (+2 LONG)")
        elif oi_data['oi_bias'] == 'BEARISH':
            short_score += 2
            reasons.append("OI bias BEARISH — Call wall below (+2 SHORT)")
        elif oi_data['oi_bias'] == 'RANGE BOUND':
            long_score += 1
            short_score += 1
            reasons.append("OI Range Bound (+1 BOTH)")

        if oi_data['pcr'] > 1.3:
            long_score += 1
            reasons.append(f"PCR {oi_data['pcr']:.2f} > 1.3 — Bullish (+1 LONG)")
        elif oi_data['pcr'] < 0.7:
            short_score += 1
            reasons.append(f"PCR {oi_data['pcr']:.2f} < 0.7 — Bearish (+1 SHORT)")

    # FII/DII flow
    if fii_data:
        if fii_data['fii_net'] > 0:
            long_score += 1
            reasons.append("FII buying last 3 days (+1 LONG)")
        elif fii_data['fii_net'] < 0:
            short_score += 1
            reasons.append("FII selling last 3 days (+1 SHORT)")

    total_score = long_score + short_score
    confidence  = max(long_score, short_score) / total_score * 100 if total_score > 0 else 50

    print(f"\n  SIGNAL SCORES:")
    for r in reasons:
        print(f"    • {r}")

    print(f"\n  LONG Score  : {long_score}")
    print(f"  SHORT Score : {short_score}")
    print(f"  Confidence  : {confidence:.0f}%")

    # Decision
    if long_score > short_score and confidence >= 60:
        decision = "LONG ONLY"
        decision_icon = "🟢"
    elif short_score > long_score and confidence >= 60:
        decision = "SHORT ONLY"
        decision_icon = "🔴"
    elif abs(long_score - short_score) <= 1:
        decision = "BOTH SIGNALS"
        decision_icon = "🟡"
    else:
        decision = "SKIP TODAY"
        decision_icon = "⚪"

    print(f"\n  ➤ DECISION: {decision_icon} {decision}")

    # ORB Setup for today
    if levels and oi_data and decision != "SKIP TODAY":
        spot = oi_data['spot']
        call_wall = oi_data['call_wall']
        put_wall  = oi_data['put_wall']

        print(f"\n{'─'*70}")
        print(f"  ORB SETUP FOR TODAY (9:15 AM → 9:45 AM)")
        print(f"{'─'*70}")
        print(f"  Spot Price      : {spot:,.2f}")
        print(f"\n  CALL WALL       : {call_wall:,}  ← Do NOT go LONG above this")
        print(f"  PUT WALL        : {put_wall:,}   ← Do NOT go SHORT below this")
        print(f"\n  Prev Day High   : {levels['prev_high']:,.2f}  ← Watch for resistance")
        print(f"  Prev Day Low    : {levels['prev_low']:,.2f}  ← Watch for support")

        print(f"\n  AT 9:45 AM — Calculate Opening Range then:")
        if decision in ["LONG ONLY", "BOTH SIGNALS"]:
            print(f"  🟢 LONG Entry  = Opening Range HIGH + 5 pts")
            print(f"     Target      = Entry + Range Size")
            print(f"     Stop        = Opening Range LOW")
            print(f"     ⚠️  Skip LONG if Entry > {call_wall:,} (call wall)")
        if decision in ["SHORT ONLY", "BOTH SIGNALS"]:
            print(f"  🔴 SHORT Entry = Opening Range LOW - 5 pts")
            print(f"     Target      = Entry - Range Size")
            print(f"     Stop        = Opening Range HIGH")
            print(f"     ⚠️  Skip SHORT if Entry < {put_wall:,} (put wall)")

        print(f"\n  ✅ SKIP TRADE IF: Opening Range < 30 pts (too narrow, false signals)")

    return {
        'decision': decision,
        'long_score': long_score,
        'short_score': short_score,
        'confidence': confidence,
    }


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    now = datetime.now()
    print("\n" + "="*70)
    print(f"ORB PRE-MARKET DASHBOARD")
    print(f"Date: {now.strftime('%A, %d %B %Y')}")
    print(f"Time: {now.strftime('%H:%M:%S IST')}")
    print("="*70)

    # Run all analyses
    global_data = fetch_global_markets()
    levels      = fetch_key_levels()
    oi_data     = fetch_options_oi()
    fii_data    = fetch_fii_dii()
    decision    = make_trade_decision(global_data, levels, oi_data, fii_data)

    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"  Global Bias   : {global_data['bias'] if global_data else 'N/A'}")
    print(f"  Trend Bias    : {levels['trend_bias'] if levels else 'N/A'}")
    print(f"  OI Bias       : {oi_data['oi_bias'] if oi_data else 'N/A'}")
    print(f"  FII Flow      : {fii_data['bias'] if fii_data else 'N/A'}")
    print(f"  PCR           : {oi_data['pcr']:.2f} — {oi_data['pcr_signal'] if oi_data else 'N/A'}")
    print(f"\n  ➤ FINAL CALL  : {decision['decision']}  ({decision['confidence']:.0f}% confidence)")
    print("="*70 + "\n")

if __name__ == "__main__":
    main()
