# Rust vs Python: Benchmarking množenja matrica

Seminarski rad koji poredi performanse različitih algoritama za množenje matrica implementiranih u Rustu i Pythonu.

## Algoritmi

### 1. Iterativno množenje (Naive)

Najjednostavniji algoritam - tri ugnježdene petlje:

```
C[i][j] = suma(A[i][k] * B[k][j]) za sve k
```

**Složenost:** O(n³)

Prolazi kroz svaki element rezultujuće matrice i računa ga kao skalarni proizvod odgovarajuće vrste i kolone. Spor je jer radi n³ operacija, ali je prost i radi uvek.

### 2. Divide and Conquer

Ovaj algoritam deli matricu na 4 podmatrice i rekurzivno ih množi. Matrica se deli na kvadrante:

```
| A11  A12 |   | B11  B12 |
| A21  A22 | × | B21  B22 |
```

Da bi se dobila matrica C11, potrebno je: A11×B11 + A12×B21, i tako dalje za ostale kvadrante.

**Složenost:** I dalje O(n³), ali bolje radi sa keš memorijom

Kada se matrica deli na manje delove, ti delovi lepše staju u CPU keš. Radi se sa manjim blokovima koji su već učitani.

**Threshold:** Algoritam koristi prag (threshold) - kad matrica postane dovoljno mala (64×64), prelazi na obično množenje jer nema smisla deliti dalje.

### 3. Strassen

Strassen je shvatio da nije potrebno raditi 8 množenja podmatrica, već je 7 dovoljno.

Umesto 8 množenja:

- C11 = A11×B11 + A12×B21
- C12 = A11×B12 + A12×B22
- C21 = A21×B11 + A22×B21
- C22 = A21×B12 + A22×B22

Strassen računa 7 "magičnih" proizvoda:

- M1 = (A11 + A22) × (B11 + B22)
- M2 = (A21 + A22) × B11
- M3 = A11 × (B12 - B22)
- M4 = A22 × (B21 - B11)
- M5 = (A11 + A12) × B22
- M6 = (A21 - A11) × (B11 + B12)
- M7 = (A12 - A22) × (B21 + B22)

Onda kombinuje te proizvode da dobije C11, C12, C21, C22. Komplikovano, ali radi manje množenja.

**Složenost:** O(n^2.807) - bolje od O(n³)!

**Problem:** Radi više sabiranja i oduzimanja, pa tek za veće matrice počinje da isplati. Za male je čak i sporiji od naivnog.

### Paralelne verzije

I Divide & Conquer i Strassen imaju paralelne verzije. Kad deliš posao na podmatrice, te podmatrice se mogu množiti istovremeno na različitim CPU jezgrima.

- **Rust verzija:** Koristi `rayon` biblioteku koja deli posao preko thread pool-a. Lagano, efikasno.
- **Python verzija:** Koristi `ProcessPoolExecutor` koji pravi nove procese. Sporije zbog GIL-a (Global Interpreter Lock).

## Zašto je Rust brži?

### 1. Kompajlirani kod vs interpretirani

Rust kod se kompajlira direktno u mašinski kod koji CPU izvršava. Python kod prolazi kroz interpreter koji čita kod liniju po liniju i odlučuje šta da uradi.

### 2. Tip podataka i memorija

Rust zna u vreme kompajliranja da je `f64` tačno 8 bajtova. Može da alocira niz brojeva kao jedan kompaktan blok memorije. Python liste su niz pokazivača na objekte koji mogu biti bilo gde u memoriji. Svaki `float` u Pythonu je Python objekat sa headerom, tipom, reference count-om...

Primer:

- Rust: `vec![1.0, 2.0, 3.0]` = 24 bajta, sve pored sebe
- Python: `[1.0, 2.0, 3.0]` = 3 pokazivača + 3 Python float objekta, razbacan po memoriji

### 3. Keš lokalnost

Kad CPU učita podatak iz RAM-a, učita i okolne podatke u keš liniju (obično 64 bajta). Rust matrice su kontinualni blokovi - jedan broj se ucita i dobiješ gratis narednih nekoliko. Python matrice su liste listi - svaka lista je negde drugde, svaki pristup je potencijalno promašaj keša.

### 4. Optimizacije kompajlera

Rust kompajler (LLVM) vidi ceo kod i može:

- Unroll-ovati petlje (ponoviti telo umesto da skače)
- Vektorizovati (koristiti SIMD instrukcije da radi 4-8 operacija odjednom)
- Inline-ovati funkcije
- Eliminisati dead code

Python ne može. Sve radi runtime.

### 5. Overhead pozivanja funkcija

Svaki poziv funkcije u Pythonu ima overhead - lookup imena, provera argumenata, alokacija frame-a... Rust funkcije se uglavnom inline-uju ili su trivijalan jump.

Kad se radi množenje matrica sa tri ugnježdene petlje, to su milioni poziva funkcija za pristup elementima. U Pythonu svaki `A[i][j]` je poziv `__getitem__`. U Rustu to je kalkulacija offseta i dereferenciranje pokazivača - par instrukcija.

### 6. Paralelizacija

- **Rust:** `rayon` koristi work-stealing thread pool. Thread-ovi dele memoriju, preklapanje je jeftino.
- **Python:** GIL (Global Interpreter Lock) ne dozvoljava true paralelizaciju, mora da koristi multiprocessing. Svaki proces ima svoju memoriju, prebacivanje podataka je sporo, overhead je ogroman.

### 7. Zero-cost abstrakcije

U Rustu, pisanje `for` petlje, iteratora, ili ručno index-ovanje - sve se kompajlira u isti mašinski kod. U Pythonu, svaka od tih opcija ima različit overhead.

## Kako pokrenuti benchmark

```bash
./run_benchmarks.sh
```

Script će:

1. Kompajlirati Rust verziju (release mode sa optimizacijama)
2. Pokrenuti Rust benchmark
3. Pokrenuti Python benchmark
4. Ispisati rezultate

## Rezultati

Rezultati se čuvaju u JSON fajlovima:

- `benchmark_results_rust.json`
- `benchmark_results_python.json`

Rust je:

- **10-50× brži** za sekvencijalne algoritme
- **20-100× brži** za paralelne algoritme (zbog boljeg threadinga)

## Zaključak

Python je odličan za brzo pisanje koda, prototipovanje, machine learning (gde poziva C biblioteke ispod haube). Ali kad treba sirova računska snaga i direktna kontrola nad memorijom i CPU-om, Rust dominira.

Za stvarne numeričke proračune, Python obično koristi NumPy (koji je napisan u C) ili poziva GPU. Ali kad se pravi algoritam od nule u cistom Python-u, to moze biti veoma to je sporo.

## Autor

Ivan Radmilovic E2-49-2025
