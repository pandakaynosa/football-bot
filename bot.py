"""
Football Layer System Prediction Bot
Implements the Layer System framework for value-based football betting predictions.

Core principle (from the framework):
- Read the table by competitive layers, not raw rank
- Only output predictions where structural gap is strong (Layer 1 vs 4, 1 vs 3)
- Filter same-layer matches as high-variance (skip them)
- Match the betting market to the dominance pattern
"""

import os
import logging
from datetime import datetime, timedelta, timezone
from collections import defaultdict
import requests
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes
from telegram.constants import ParseMode
from apscheduler.schedulers.asyncio import AsyncIOScheduler

# --- Logging ---
logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# --- Configuration ---
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
FOOTBALL_API_KEY = os.environ.get("FOOTBALL_API_KEY")
CHAT_ID = os.environ.get("CHAT_ID")  # for scheduled sends
SCHEDULE_HOUR = int(os.environ.get("SCHEDULE_HOUR", "9"))   # 24h, default 9 AM
SCHEDULE_MINUTE = int(os.environ.get("SCHEDULE_MINUTE", "0"))

API_BASE = "https://api.football-data.org/v4"
HEADERS = {"X-Auth-Token": FOOTBALL_API_KEY} if FOOTBALL_API_KEY else {}

# Free-tier competitions on football-data.org
COMPETITIONS = {
    "PL":  "Premier League",
    "PD":  "La Liga",
    "SA":  "Serie A",
    "BL1": "Bundesliga",
    "FL1": "Ligue 1",
    "DED": "Eredivisie",
    "PPL": "Primeira Liga",
    "ELC": "Championship",
    "BSA": "Brasileirao",
    "CL":  "Champions League",
    "CLI": "Copa Libertadores",
}

# Min confidence threshold - only ship picks at or above this
MIN_CONFIDENCE = 65


# --- Data fetching ---
def fetch_standings(competition_code):
    """Pull the current league table for a competition."""
    try:
        url = f"{API_BASE}/competitions/{competition_code}/standings"
        r = requests.get(url, headers=HEADERS, timeout=15)
        if r.status_code != 200:
            logger.warning(f"Standings {competition_code}: HTTP {r.status_code}")
            return None
        data = r.json()
        # Some competitions have multiple stages; grab the TOTAL standings
        for s in data.get("standings", []):
            if s.get("type") == "TOTAL":
                return s.get("table", [])
        return None
    except Exception as e:
        logger.error(f"fetch_standings error {competition_code}: {e}")
        return None


def fetch_fixtures(competition_code, days_ahead=2):
    """Pull upcoming fixtures within the next N days."""
    try:
        today = datetime.now(timezone.utc).date()
        end = today + timedelta(days=days_ahead)
        url = f"{API_BASE}/competitions/{competition_code}/matches"
        params = {
            "dateFrom": today.isoformat(),
            "dateTo": end.isoformat(),
            "status": "SCHEDULED,TIMED",
        }
        r = requests.get(url, headers=HEADERS, params=params, timeout=15)
        if r.status_code != 200:
            return []
        return r.json().get("matches", [])
    except Exception as e:
        logger.error(f"fetch_fixtures error {competition_code}: {e}")
        return []


# --- Layer System logic ---
def assign_layers(table):
    """
    Divide the table into 4 layers as per Section 2.2 of the framework.
    Layer 1 = Dominance, Layer 2 = Stability, Layer 3 = Neutral, Layer 4 = Survival.
    """
    if not table:
        return {}
    n = len(table)
    size = max(1, n // 4)
    layers = {}
    for i, row in enumerate(table):
        team_id = row["team"]["id"]
        if i < size:
            layer = 1
        elif i < size * 2:
            layer = 2
        elif i < size * 3:
            layer = 3
        else:
            layer = 4
        layers[team_id] = {
            "layer": layer,
            "position": row["position"],
            "played": row["playedGames"],
            "won": row["won"],
            "draw": row["draw"],
            "lost": row["lost"],
            "points": row["points"],
            "gf": row["goalsFor"],
            "ga": row["goalsAgainst"],
            "gd": row["goalDifference"],
            "ppg": round(row["points"] / max(1, row["playedGames"]), 2),
            "name": row["team"]["name"],
        }
    return layers


def classify_matchup(home, away):
    """
    Apply Chapter 3 logic: identify the structural favorite from the matchup.
    Returns (favorite, underdog, gap_strength).
    """
    h_layer = home["layer"]
    a_layer = away["layer"]
    diff = abs(h_layer - a_layer)

    if diff == 0:
        return None, None, "equal"   # same layer = high variance, skip
    if diff >= 2:
        gap = "strong"
    else:
        gap = "moderate"

    # Lower layer number = stronger team
    favorite = home if h_layer < a_layer else away
    underdog = away if h_layer < a_layer else home
    return favorite, underdog, gap


def pick_market(favorite, underdog, gap, fav_is_home):
    """
    Section 5.1: convert structural advantage into market selection.
    Returns dict with market, pick, confidence (%), and reasoning.
    """
    fav_ppg = favorite["ppg"]
    und_ppg = underdog["ppg"]
    fav_gd = favorite["gd"]
    und_gd = underdog["gd"]
    fav_gpg = favorite["gf"] / max(1, favorite["played"])

    # Scoring strength signals dominance vs narrow-win pattern
    strong_attack = fav_gpg >= 1.7
    strong_defense = (favorite["ga"] / max(1, favorite["played"])) <= 1.0
    underdog_weak_def = (underdog["ga"] / max(1, underdog["played"])) >= 1.6
    ppg_gap = fav_ppg - und_ppg

    if gap == "strong":
        # Layer 1 vs Layer 4 territory — Section 5.1
        if strong_attack and underdog_weak_def and ppg_gap >= 0.8:
            confidence = 78 if fav_is_home else 72
            return {
                "market": "Match Winner",
                "pick": favorite["name"],
                "confidence": confidence,
                "reasoning": f"Layer gap + {fav_gpg:.1f} goals/game, opponent concedes {underdog['ga']/max(1,underdog['played']):.1f}/g",
            }
        elif strong_attack and underdog_weak_def:
            return {
                "market": "Over 1.5 Goals",
                "pick": "Over 1.5",
                "confidence": 75,
                "reasoning": f"Strong attack ({fav_gpg:.1f}/g) vs leaky defense ({underdog['ga']/max(1,underdog['played']):.1f}/g)",
            }
        else:
            # Dominance exists but wins are narrow → Draw No Bet
            return {
                "market": "Draw No Bet",
                "pick": favorite["name"],
                "confidence": 68,
                "reasoning": "Structural superiority but margins are tight — DNB protects stake",
            }

    elif gap == "moderate":
        # Layer 1 vs 2, 2 vs 3, 3 vs 4 — Section 5.1: avoid aggressive handicaps
        if strong_attack and ppg_gap >= 0.5:
            return {
                "market": "Over 1.5 Goals",
                "pick": "Over 1.5",
                "confidence": 66,
                "reasoning": f"Moderate gap, scoring trend supports goals ({fav_gpg:.1f}/g)",
            }
        else:
            # Below threshold — caller will filter this out
            return {
                "market": "Draw No Bet",
                "pick": favorite["name"],
                "confidence": 60,
                "reasoning": "Moderate edge, narrow win pattern",
            }

    return None


def build_predictions():
    """
    Run the full pipeline across every competition and return only
    high-confidence picks that pass the Layer System filters.
    """
    picks = []
    for code, name in COMPETITIONS.items():
        table = fetch_standings(code)
        if not table:
            continue
        layers = assign_layers(table)
        fixtures = fetch_fixtures(code, days_ahead=2)

        for match in fixtures:
            home_id = match["homeTeam"]["id"]
            away_id = match["awayTeam"]["id"]
            if home_id not in layers or away_id not in layers:
                continue

            home = layers[home_id]
            away = layers[away_id]

            # Section 5.5: skip early-season noise
            if home["played"] < 6 or away["played"] < 6:
                continue

            favorite, underdog, gap = classify_matchup(home, away)
            if gap == "equal":
                continue  # same-layer = skip per framework

            fav_is_home = (favorite["name"] == home["name"])
            pick = pick_market(favorite, underdog, gap, fav_is_home)
            if not pick or pick["confidence"] < MIN_CONFIDENCE:
                continue

            kickoff = match.get("utcDate", "")
            try:
                ko_dt = datetime.fromisoformat(kickoff.replace("Z", "+00:00"))
                ko_str = ko_dt.strftime("%a %d %b · %H:%M UTC")
            except Exception:
                ko_str = kickoff

            picks.append({
                "league": name,
                "kickoff": ko_str,
                "home": home["name"],
                "away": away["name"],
                "home_pos": home["position"],
                "away_pos": away["position"],
                "home_layer": home["layer"],
                "away_layer": away["layer"],
                "gap": gap,
                "market": pick["market"],
                "pick": pick["pick"],
                "confidence": pick["confidence"],
                "reasoning": pick["reasoning"],
            })

    picks.sort(key=lambda p: p["confidence"], reverse=True)
    return picks


def format_message(picks):
    """Telegram-friendly Markdown output."""
    if not picks:
        return ("⚠️ *No qualifying predictions today.*\n\n"
                "The Layer System filtered out everything — either no matches today, "
                "or all upcoming fixtures fall in same-layer / high-variance territory.\n\n"
                "_Discipline means accepting that not every day offers value._")

    lines = [f"⚽️ *Football Predictions — {datetime.now().strftime('%a %d %b %Y')}*",
             f"_Layer System · min confidence {MIN_CONFIDENCE}%_\n"]

    for i, p in enumerate(picks[:10], 1):
        gap_emoji = "🔥" if p["gap"] == "strong" else "⚡️"
        lines.append(
            f"*{i}. {p['home']} vs {p['away']}*\n"
            f"🏆 {p['league']} · 🕒 {p['kickoff']}\n"
            f"📊 Layer {p['home_layer']} (#{p['home_pos']}) vs "
            f"Layer {p['away_layer']} (#{p['away_pos']}) {gap_emoji}\n"
            f"🎯 *{p['market']}:* {p['pick']}\n"
            f"📈 Confidence: *{p['confidence']}%*\n"
            f"💡 _{p['reasoning']}_\n"
        )

    lines.append("⚠️ _Bet responsibly. The system reduces randomness — it does not eliminate it. "
                 "Evaluate over 50–100 bets, not 5._")
    return "\n".join(lines)


# --- Telegram handlers ---
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    chat_id = update.effective_chat.id
    await update.message.reply_text(
        f"👋 Welcome to your Football Layer System bot!\n\n"
        f"Your chat ID: `{chat_id}`\n"
        f"_(save this for scheduled alerts)_\n\n"
        "*Commands:*\n"
        "/predict — get today's high-confidence picks\n"
        "/leagues — show covered leagues\n"
        "/help — show this message",
        parse_mode=ParseMode.MARKDOWN,
    )


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "*How it works:*\n\n"
        "Every competition's table is split into 4 competitive layers. "
        "Only matches with a clear structural gap (Layer 1 vs 3 or 1 vs 4) make the cut. "
        "Same-layer matches are filtered as high-variance.\n\n"
        "Each surviving pick gets a market chosen by dominance pattern: "
        "Match Winner for clean dominance, Over 1.5 for goal-trend matches, "
        "Draw No Bet when the edge is real but margins are tight.\n\n"
        "*Commands:*\n"
        "/predict — today's picks\n"
        "/leagues — covered leagues\n",
        parse_mode=ParseMode.MARKDOWN,
    )


async def leagues_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    txt = "*Covered competitions:*\n\n" + "\n".join(f"• {n}" for n in COMPETITIONS.values())
    await update.message.reply_text(txt, parse_mode=ParseMode.MARKDOWN)


async def predict_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text("🔄 Crunching tables and applying Layer System... give me ~30s.")
    try:
        picks = build_predictions()
        msg = format_message(picks)
        # Telegram messages cap at 4096 chars
        for chunk in [msg[i:i+4000] for i in range(0, len(msg), 4000)]:
            await update.message.reply_text(chunk, parse_mode=ParseMode.MARKDOWN)
    except Exception as e:
        logger.error(f"predict error: {e}")
        await update.message.reply_text(f"❌ Error generating predictions: {e}")


async def scheduled_send(application):
    """Daily auto-send to your saved CHAT_ID."""
    if not CHAT_ID:
        logger.warning("CHAT_ID not set — skipping scheduled send")
        return
    try:
        picks = build_predictions()
        msg = format_message(picks)
        for chunk in [msg[i:i+4000] for i in range(0, len(msg), 4000)]:
            await application.bot.send_message(
                chat_id=CHAT_ID, text=chunk, parse_mode=ParseMode.MARKDOWN
            )
        logger.info("Scheduled predictions sent")
    except Exception as e:
        logger.error(f"scheduled_send error: {e}")


# --- Main ---
def main():
    if not TELEGRAM_TOKEN:
        raise RuntimeError("TELEGRAM_TOKEN env var missing")
    if not FOOTBALL_API_KEY:
        raise RuntimeError("FOOTBALL_API_KEY env var missing")

    app = Application.builder().token(TELEGRAM_TOKEN).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("leagues", leagues_cmd))
    app.add_handler(CommandHandler("predict", predict_cmd))

    if CHAT_ID:
        scheduler = AsyncIOScheduler(timezone="UTC")
        scheduler.add_job(
            scheduled_send,
            "cron",
            hour=SCHEDULE_HOUR,
            minute=SCHEDULE_MINUTE,
            args=[app],
        )
        scheduler.start()
        logger.info(f"Scheduled daily send at {SCHEDULE_HOUR:02d}:{SCHEDULE_MINUTE:02d} UTC")

    logger.info("Bot starting...")
    app.run_polling()


if __name__ == "__main__":
    main()
