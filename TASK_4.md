i want to production grade the algorithm the code is too messy



so im thinking



uetsc/strategy --> former way of addressing the research

uetsh/strategy --> former way of addressing the live strategy



how should we chang ethe name? im thinking we do this



uetsc --> meaning uets cold. something that operates on the backline

|\_ exchange --> adaptor to the CryptoL1, cryptoL2 data, etc

|\_ strategy--> this is where uetsc/strategy is now in. should be a mirror of uets's strategy



and you'd see smt like



strategy

|\_ strategy.example (the template strataegy)

|\_ ofmr

|\_ mean_reversion

|\_ options_arbitrage

|\_ ...



and inside of strategy.example, the most important files to have:

- trade.yaml --> the settings used for trading and will be used to mirror
- feature.py
- strategy.py

they should be in root. everything else should only be interacted via feature and strategy. they have a function which they use.



uetsh --> this is the current uets. this means uets hot or the live should operate on the frontline

|\_ strategy --> exact same layout as python counterpart

|\_ keep everything else



inside each strategy its the exact same but theyre all .rs

- trade.yaml --> the canonical settings used for trading.
  Configuration hierarchy & resolution:
  - `preset: true`: use the canonical research counterpart from `uetsc/strategy/<name>/trade.yaml`.
  - `preset: false`: use the hot bundle's local model, feature, and trade values.
- feature.rs
- strategy.rs



Thats the file structuring. however, whats important is how it works



"This is very important. I genuinely believe we should make it very structured where everything should follow this format. if i recall we use unix-domain sockets to follow this structure? The strategies themselves are workers (or unix-domain sockets too? check this). for example, btcusdt, ethusdt, etc their sockets. So when the data from the provider unix-domain side i believe returns the data in the form of the aggTrades and orderbook depth (20) parsed through the event merger to make it a singular streamer yes? when you establish a connection ofmr@ethusdt you are establishing a worker to a socket. So you notice how throughout this entire thing, we would only have one source of truth? you may have 10 workers like ofmr, volatilitydecay, trend-trading, etc but if you do {strategy}@ticker, you are using just that one ticker that supports 10 strategies meaning the data between all those 10 strategies are completely consistent."



thats what im planning to have. so we already have unix domain sockets established.&#x20;



Looking at features.py we maintain fixed names of some functions which are precision(), compute_features(). feature.rs and feature.py are the first one to accept this data. precision() is used to keep track of the timeframes (you want to read this websocket data in 1min timeframe? 5 min timeframe? ticks? etc). the compute features is the one used to calculate it. SO you can reuse precision() multiple times for the operations like



multi_leg(tickerA, tickerB, tickerC) what this does is when we define the strategy, we no longer do it just by ofmr@btcusdt. we do it by ofmr@[binance:btcusdt, bybit:btcusdt, deribit:option_ticker] and multi leg will parse the data. using a ring lock buffer might be good (kinda like mutex but no overhead)



compute_features(): --> must have in every features.rs

a = precision(data, orderflow_features, "1min")

b= precision(data, price_features, "5min")&#x20;

c = combine(a,b)

return c --> what strategy will receive



So on however you want to use. so we already have a preincluded library specifically for this. precision, merging, etc to make the datastream perfect and straight up consistent. once it passes features.rs, we move over to strategy.rs which is now responsible for this:



one function here. very important



strategy(): --> purely the strategy rules. so for example what the ml txt file determines (or if we use a fixed trading rule, then we use smt like abs zscore>2? then long or short). But the long or short isnt exactly a function. its directly a call to the market like market_order(qty, asset) or stop_order(qty, asset, price) or limit_order(qty, asset, price). this is whats ultimately routed to the uets trader component pipeline that routes to [live-test, live-trade, test-net] which overrides the functions (for example live-test use limit_order, market_order, etc to just telemetry, etc. For live-trade, then itll probably use the integration with real limit market order in the exchange, then use the broker get account capital to directly route to there).&#x20;



So the point is strategy and features files should purely only have those functions. nothing else. everything should be imported and taken from a subfolder inside that strategy.



And we need to documentize this in readme and example VERY CLEARLY.



Wdyt this is prod grade?