
#Format prompt w/ no today's price data
def format_prompt(row, article_context=5, price_context=80):
    base = "Current and past market data: "

    today_return = round(row["BZ=F"], 6)
    p5_return = round(row["bz_past5"], 6) if not np.isnan(row["bz_past5"]) else "unknown"
    p30_return = round(row["bz_past30"], 6) if not np.isnan(row["bz_past30"]) else "unknown"
    p80_return = round(row["bz_past80"], 6) if not np.isnan(row["bz_past80"]) else "unknown"

    today_articles = " ||".join(row["Article_list"]) if len(row["Article_list"]) > 1 else "None"
    today_articles = "Headlines today: " + today_articles

    #Adding hisstorical article context
    if article_context == 5:
        past_articles = " ||".join(row["past_articles5"]) if len(row["past_articles5"]) > 1 else "None"
        past_articles = "Headlines (past 5 days): " + past_articles
    elif article_context == 30:
        past_articles = " ||".join(row["past_articles5"]) if len(row["past_articles5"]) > 1 else "None"
        past_articles = "Headlines (past 5 days): " + past_articles
        past_30_articles = " ||".join(row["past_articles30"]) if len(row["past_articles30"]) > 1 else "None"
        past_30_articles = "Headlines (past 30 days): " + past_30_articles
        past_articles = past_articles + "\n\n" + past_30_articles
    elif article_context == 80:
        past_articles = " ||".join(row["past_articles5"]) if len(row["past_articles5"]) > 1 else "None"
        past_articles = "Headlines (past 5 days): " + past_articles
        past_30_articles = " ||".join(row["past_articles30"]) if len(row["past_articles30"]) > 1 else "None"
        past_30_articles = "Headlines (past 30 days): " + past_30_articles
        past_80_articles = " ||".join(row["past_articles80"]) if len(row["past_articles80"]) > 1 else "None"
        past_80_articles = "Headlines (past 80 days): " + past_80_articles
        past_articles = past_articles + "\n\n" + past_30_articles + "\n\n" + past_80_articles
    else:
        raise ValueError(f"Invalid article context: {article_context} Must be 5, 30, or 80")
    
    #Adding historical price context
    past_price = ""
    if price_context == 5:
        past_price = past_price + f"Past 5 days: {p5_return}"
    elif price_context == 30:
        past_price = past_price + f"Past 5 days: {p5_return}"
        past_price = past_price + f", Past 30 days: {p30_return}"
    elif price_context == 80:
        past_price = past_price + f"Past 5 days: {p5_return}"
        past_price = past_price + f", Past 30 days: {p30_return}"
        past_price = past_price + f", Past 80 days: {p80_return}"
    else:
        raise ValueError(f"Invalid price context: {price_context} Must be 5, 30, or 80")
        
    market_data = "Cumulative Return values - " + past_price

    return base + "\n" + market_data + "\n\n" + "\n\n" + past_articles + "\n\n"