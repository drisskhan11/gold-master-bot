import os
import asyncio
import requests
import pandas as pd
import feedparser
from datetime import datetime, timezone
from telegram import Bot
from groq import Groq
from openai import OpenAI

# --- الإعدادات ---
TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")
TWELVEDATA_API_KEY = os.environ.get("TWELVEDATA_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

groq_client = Groq(api_key=GROQ_API_KEY)
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)

ACCOUNT_BALANCE = 100.0
RISK_PERCENT = 2.0

def get_market_data(symbol="XAU/USD"):
    url = f"https://api.twelvedata.com/time_series?symbol={symbol}&interval=5min&outputsize=100&apikey={TWELVEDATA_API_KEY}"
    response = requests.get(url).json()
    if "values" not in response: return None
    
    df = pd.DataFrame(response["values"])
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.set_index('datetime', inplace=True)
    df = df.sort_index()
    df = df.astype(float)
    
    # RSI & MACD
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    exp1 = df['close'].ewm(span=12, adjust=False).mean()
    exp2 = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # EMA & ATR
    df['EMA_20'] = df['close'].ewm(span=20, adjust=False).mean()
    df['EMA_50'] = df['close'].ewm(span=50, adjust=False).mean()
    high_low = df['high'] - df['low']
    high_close = (df['high'] - df['close'].shift()).abs()
    low_close = (df['low'] - df['close'].shift()).abs()
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = ranges.max(axis=1)
    df['ATR'] = true_range.rolling(14).mean()
    
    latest = df.iloc[-1]
    return {
        "price": latest['close'], "rsi": round(latest['RSI'], 2),
        "macd": round(latest['MACD'], 2), "macd_signal": round(latest['MACD_Signal'], 2),
        "ema_20": round(latest['EMA_20'], 2), "ema_50": round(latest['EMA_50'], 2),
        "atr": round(latest['ATR'], 3),
    }

def get_news_sentiment():
    feeds = ["https://www.mining.com/feed/", "https://www.fxstreet.com/rss/news"]
    keywords = ["gold", "xau", "dollar", "fed", "inflation"]
    news_list = []
    for url in feeds:
        try:
            feed = feedparser.parse(url)
            for entry in feed.entries[:10]:
                title = entry.get('title', '')
                if any(kw in title.lower() for kw in keywords):
                    news_list.append(f"- {title}")
        except: continue
    
    news_text = "\n".join(list(dict.fromkeys(news_list))[:5])
    if not news_text: return "NEUTRAL", "لا توجد أخبار."
    
    prompt = f"""
    حلل هذه الأخبار وحدد تأثيرها على الذهب. أجب بكلمة واحدة فقط: BULLISH (إيجابي) أو BEARISH (سلبي) أو NEUTRAL (محايد).
    الأخبار:
    {news_text}
    """
    try:
        res = groq_client.chat.completions.create(
            model="openai/gpt-oss-120b", messages=[{"role": "user", "content": prompt}], max_tokens=10
        )
        sentiment = res.choices[0].message.content.strip().upper()
        if "BULLISH" in sentiment: return "BULLISH", news_text
        elif "BEARISH" in sentiment: return "BEARISH", news_text
        else: return "NEUTRAL", news_text
    except: return "NEUTRAL", news_text

def calculate_technical_signal(data):
    price, ema20, ema50, rsi = data['price'], data['ema_20'], data['ema_50'], data['rsi']
    macd, macd_signal, atr = data['macd'], data['macd_signal'], data['atr']
    
    if price > ema20 and ema20 > ema50 and 40 < rsi < 70 and macd > macd_signal:
        return "BUY", atr
    elif price < ema20 and ema20 < ema50 and 30 < rsi < 60 and macd < macd_signal:
        return "SELL", atr
    return "NEUTRAL", atr

def calculate_lot_size(balance, risk_percent, sl_pips):
    risk_amount = balance * (risk_percent / 100)
    if sl_pips == 0: return 0.01
    return max(0.01, round(risk_amount / (sl_pips * 10), 2))

def is_trading_session():
    now = datetime.now(timezone.utc)
    return 8 <= now.hour < 16

async def main():
    bot = Bot(token=TELEGRAM_TOKEN)
    if not is_trading_session():
        print("خارج أوقات السيولة.")
        return
    
    data = get_market_data()
    if not data: return

    tech_signal, atr = calculate_technical_signal(data)
    news_sentiment, news_text = get_news_sentiment()
    
    final_decision = "WAIT"
    reason = ""
    
    # التحقق المتبادل (Confluence)
    if tech_signal == "BUY" and news_sentiment == "BULLISH":
        final_decision = "STRONG BUY"
        reason = "التحليل التقني والأخبار متفافقين على الصعود."
    elif tech_signal == "SELL" and news_sentiment == "BEARISH":
        final_decision = "STRONG SELL"
        reason = "التحليل التقني والأخبار متفافقين على الهبوط."
    elif tech_signal == "BUY" and news_sentiment == "BEARISH":
        final_decision = "CONFLICT"
        reason = "التقني كيقول شراء ولكن الأخبار سلبية. انتظر."
    elif tech_signal == "SELL" and news_sentiment == "BULLISH":
        final_decision = "CONFLICT"
        reason = "التقني كيقول بيع ولكن الأخبار إيجابية. انتظر."
    else:
        final_decision = "WAIT"
        reason = "لا توجد إشارة واضحة أو الأخبار محايدة."

    # إدارة المخاطر (إلا كان قرار قوي)
    entry, sl, tp, lot_size = 0, 0, 0, 0
    if final_decision in ["STRONG BUY", "STRONG SELL"]:
        entry = data['price']
        if final_decision == "STRONG BUY":
            sl = entry - (atr * 1.5)
            tp = entry + (atr * 3.0)
        else:
            sl = entry + (atr * 1.5)
            tp = entry - (atr * 3.0)
        sl_pips = abs(entry - sl) * 100
        lot_size = calculate_lot_size(ACCOUNT_BALANCE, RISK_PERCENT, sl_pips)

    # إرسال الرسالة
    message = f"""
🧠 **قرار العقل المدبر (Master Bot)** 🧠

📊 **التحليل التقني:** {tech_signal}
📰 **تحليل الأخبار:** {news_sentiment}

⚖️ **القرار النهائي:** **{final_decision}**
📝 **السبب:** {reason}

💰 السعر الحالي: {data['price']}
📈 RSI: {data['rsi']} | MACD: {data['macd']}
"""
    
    if final_decision in ["STRONG BUY", "STRONG SELL"]:
        message += f"""
🚪 الدخول: {entry}
🛑 وقف الخسارة (SL): {sl}
🎯 الهدف (TP): {tp}
📊 حجم الصفقة: {lot_size} (مخاطرة {RISK_PERCENT}%)
"""
    
    message += f"""
📰 **آخر الأخبار:**
{news_text[:200]}... (مختصر)
"""
    
    await bot.send_message(chat_id=TELEGRAM_CHAT_ID, text=message, parse_mode='Markdown')
    print("تم إرسال القرار النهائي.")

if __name__ == "__main__":
    asyncio.run(main())
