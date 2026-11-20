# Kodiranje izvora

## 1. Entropija diskretnog izvora

Neka izvor šalje simbole iz skupa $\mathcal{X} = \{x_1, \ldots, x_n\}$ s vjerojatnostima $p_1, \ldots, p_n$. Entropija izvora je

$$H(X) = -\sum_{i=1}^{n} p_i \log_2 p_i,$$

a mjeri se u bitovima po simbolu.[^1] Vrijedi $0 \le H(X) \le \log_2 n$, s jednakošću desno samo za jednoliku razdiobu.

## 2. Primjer

Izvor ima četiri simbola:

| simbol | $p_i$ | kodna riječ | $l_i$ |
|:---:|:---:|:---:|:---:|
| $a$ | $1/2$ | `0` | 1 |
| $b$ | $1/4$ | `10` | 2 |
| $c$ | $1/8$ | `110` | 3 |
| $d$ | $1/8$ | `111` | 3 |

Srednja duljina koda je $L = \sum_i p_i l_i = 1{,}75$ bita, a entropija je

$$H = \frac{1}{2} \cdot 1 + \frac{1}{4} \cdot 2 + \frac{1}{8} \cdot 3 + \frac{1}{8} \cdot 3 = 1{,}75 \text{ bita},$$

pa je kod optimalan.

## 3. Što treba zapamtiti

- Kod je **prefiksni** ako nijedna kodna riječ nije početak druge.
- Za svaki prefiksni kod vrijedi Kraftova nejednakost $\sum_i 2^{-l_i} \le 1$.
  - Obrat: za svake duljine koje je zadovoljavaju postoji prefiksni kod.
- Prvi Shannonov teorem: $H(X) \le L < H(X) + 1$.

Za blok od $k$ simbola nezavisnog izvora entropija se zbraja, pa za lanac pravila vrijedi

$$H(X_1, X_2, \ldots, X_k) = H(X_1) + H(X_2 \mid X_1) + H(X_3 \mid X_1, X_2) + \cdots + H(X_k \mid X_1, X_2, \ldots, X_{k-1}) = k \, H(X).$$

1. Izračunaj $H$ za $p = (0{,}7;\ 0{,}2;\ 0{,}1)$.
2. Konstruiraj Huffmanov kod i usporedi $L$ s $H$.

[^1]: Za logaritam po bazi $e$ jedinica je *nat*; vrijedi $1 \text{ nat} \approx 1{,}443$ bita.
