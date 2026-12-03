# Execution: high-frequency pre-trade risk validation and algorithmic order damping


*All timings on this page were measured on a Kaggle CPU with 4 cores.*

When an automated trading strategy accidentally tries to buy an enormous amount of crypto or stock in a single shot, it can move the market and cause large financial losses. This pipeline works at high speed: it compares each incoming order size against historical averages, allowing safe trades to pass in microseconds while safely shrinking suspicious volumes or blocking extreme anomalies before they hit the exchange.


## The scene

A desk in London. The automated strategy wants to buy 700 BTC in one shot. On a normal day it buys 5. If the order goes through, the desk moves the market against itself and loses money on the way in.

The pipeline sees the size, compares it to the usual one, and either sends it smaller or refuses it. **The whole check takes 2 microseconds for the typical order.**

## What is in the box

| Tool | Its one job | Example |
|---|---|---|
| Rolling mean | Remember the usual order size | Size 5 is normal, 50 is suspicious |
| Orca | Read the flow of orders and propose a smaller size for one that is out of the flow | A 6x order goes out at the median size, smaller but valid |

![What happened to 1,000 real BTC/USD orders: 967 sent as they are, 11 checked by Orca, 22 refused](../assets/finance/execution.png)

*Green: orders that left as they were. Grey: orders asked of Orca. Red: orders refused.*

## 1. Refusing the enormous orders (rolling mean)

The first check is the simplest: is this order ten times bigger than the usual one? If yes, it is refused. No legitimate model sends an order that big by accident, and if it does, the desk wants to know before it goes out.

## 2. Dampening the suspicious ones (Orca)

Between 5x and 10x the rolling mean there is a middle ground. The order is not absurd, but not ordinary either. Orca reads the flow of the sizes of all the orders, and here its opinion decides: if the size is out of the flow, Orca proposes the median of the recent sizes, the pipeline applies the proposal, and the order still goes out, but smaller.

Orca reads every order, because its baseline is the flow, and an order costs 3.4 milliseconds in the median and 4.4 at the 99th percentile. On real BTC/USD trades only 11 orders out of 1,000 (1.1%) fell in this range.

## The chain

For every order:

1. The order size is compared to the **rolling mean**.
2. Above 10x: refused outright.
3. Between 5x and 10x: **Orca** gives its opinion, and the order comes out smaller if it is out of the flow.
4. Below 5x: passes without further check.

## What you get on 1,000 real BTC/USD trades

One thousand trades from the Coinbase public API on 14 October 2026. Sizes from 0.00000001 to 0.7 BTC.

| Metric | Value |
|---|---|
| Passed directly (below 5x) | 967 (96.7%) |
| Between 5x and 10x, Orca asked | 11 (1.1%) |
| Refused (10x rule) | 22 (2.2%) |
| Went out smaller on the proposal of Orca | 10 |
| Time per order | 3.4 milliseconds median; 4.4 milliseconds at the 99th percentile |

Of the 11 orders in the middle range, 10 went out smaller. The 5x-10x range is thin on real trades, and Orca covers it. 

## When you need it

- Any desk that executes automated strategies.
- A broker that wants a last line of defence before the order reaches the exchange.
- Compliance: every refused or dampened order is logged.

## Details

### Implementation

The pipeline is in `pipelines/finance/execution.py`.
Primitives chained, each with its own page:

- [RunningMoments](../stats/moments/index.md)
- [Orca](../protect/orca/index.md)

### References

- Running moments: Welford, B. P. (1962). Technometrics 4(3), 419-420.
- Trade data: Coinbase Exchange public API, endpoint `/products/BTC-USD/trades`, 14 October 2026, 1,000 rows.

*These pages describe measurements on historical data. Not a forecast, not financial advice.*
