# Teorija informacije

## Entropija

Entropija mjeri prosječnu nesigurnost slučajne varijable $X$ s razdiobom $p(x)$:

$$H(X) = -\sum_{x} p(x) \log_2 p(x)$$

Vrijedi $0 \le H(X) \le \log_2 |\mathcal{X}|$, a jednakost na desnoj strani
postiže se samo za jednoliku razdiobu.

## Uzajamna informacija

Koliko nam $Y$ govori o $X$:

$$I(X;Y) = H(X) - H(X|Y) = \sum_{x,y} p(x,y) \log_2 \frac{p(x,y)}{p(x)p(y)}$$

- uvijek je $I(X;Y) \ge 0$
- simetrična je: $I(X;Y) = I(Y;X)$
- jednaka je nuli kad su $X$ i $Y$ nezavisne

## Kapacitet kanala

1. Kapacitet je najveća uzajamna informacija: $C = \max_{p(x)} I(X;Y)$.
2. Za AWGN kanal širine pojasa $B$ vrijedi Shannonova formula:

$$C = B \log_2 \left(1 + \frac{S}{N}\right)$$

Standardna devijacija šuma je $\sigma = \sqrt{N_0 B}$, pa je omjer
signal/šum $\frac{S}{N} = \frac{S}{N_0 B}$.

### Dijakritici

Čačkalica, ćuk, šuma, žaba, đak: č ć š ž đ Č Ć Š Ž Đ.
