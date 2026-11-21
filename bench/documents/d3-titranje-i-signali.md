# Titranje i signali

## Harmonijski oscilator

Masa $m$ na opruzi konstante $k$ giba se po zakonu

$$m \ddot{x} + k x = 0 \quad \Rightarrow \quad x(t) = A \cos(\omega_0 t + \varphi), \qquad \omega_0 = \sqrt{\frac{k}{m}}.$$

Uz prigušenje $b \dot{x}$ rješenje je

$$x(t) = A e^{-\gamma t} \cos(\omega_d t + \varphi), \quad \gamma = \frac{b}{2m}, \quad \omega_d = \sqrt{\omega_0^2 - \gamma^2}.$$

### Režimi

- slabo prigušenje: $\gamma < \omega_0$
- kritično prigušenje: $\gamma = \omega_0$
- jako prigušenje: $\gamma > \omega_0$

## Fourierov red

Periodični signal s periodom $T$ zapisujemo kao

$$x(t) = \frac{a_0}{2} + \sum_{n=1}^{\infty} \left( a_n \cos \frac{2\pi n t}{T} + b_n \sin \frac{2\pi n t}{T} \right).$$

Za pravokutni signal amplitude 1 vrijedi $b_n = \frac{4}{\pi n}$ za neparne $n$, inače $0$:

$$x(t) = \frac{4}{\pi} \sin \omega t + \frac{4}{3\pi} \sin 3\omega t + \frac{4}{5\pi} \sin 5\omega t + \frac{4}{7\pi} \sin 7\omega t + \frac{4}{9\pi} \sin 9\omega t + \frac{4}{11\pi} \sin 11\omega t + \frac{4}{13\pi} \sin 13\omega t + \cdots.$$

| veličina | oznaka | jedinica |
|---|---|---|
| frekvencija | $f$ | Hz |
| kružna frekvencija | $\omega = 2\pi f$ | rad/s |
| period | $T = 1/f$ | s |

Teorem o uzorkovanju: signal ograničen na $f_{\max}$ može se rekonstruirati ako je $f_s > 2 f_{\max}$.[^2] Za glazbu na CD-u $f_s = 44{,}1$ kHz.

1. Nacrtaj $x(t)$ za prva tri člana reda.
2. Izračunaj snagu $P = \frac{1}{T} \int_0^T |x(t)|^2 \, dt$.

[^2]: Nyquist (1928.), Shannon (1949.).
