# ACI Rules RAG — protokół sprawozdania (v7)

Projekt porównuje trzy sposoby generowania anglojęzycznych notatek z rozmów
ACI-Bench. Metoda odpowiada rozdziałom 3–4 sprawozdania.

| Wariant | Dodatkowy kontekst |
|---|---|
| A | Brak |
| B | Cztery reguły streszczania dobrane do rozmowy z bazy 60 reguł |
| C | Cztery fragmenty wiedzy medycznej dobrane z osobnego podręcznika POZ |

Generator: `Qwen/Qwen2.5-3B-Instruct`, NF4, bfloat16, CUDA. Warianty różnią
się tylko treścią dodatkowego kontekstu. Wszystkie mają wspólny prompt,
parametry i ziarna 17/42/2026. Budżet: 7168 tokenów wejścia + 1024 odpowiedzi.
Retriever: `all-MiniLM-L6-v2`, okna rozmowy 128/32, maksimum podobieństwa
kosinusowego, top-4. Bez przycinania wejścia; wykluczenia wspólne dla A/B/C.
Przebieg blokuje dopiero przekroczenie 25% wykluczonych konsultacji.
Analiza główna: test1, 40 konsultacji, do 360 notatek.

## Podręcznik dla C

Wybrano **Standard Treatment Guidelines and Essential Medicines List for South
Africa — Primary Healthcare Level**, wydanie 8 (2024), aktualizacja wrzesień
2026, National Department of Health. Jest to obszerny podręcznik postępowania
klinicznego w POZ: choroby przewlekłe, infekcje, dolegliwości narządowe,
zdrowie psychiczne i inne problemy ambulatoryjne. Nie jest to podręcznik
jednej specjalizacji ani baza reguł pisania streszczeń.

[Źródło wydawcy](https://www.health.gov.za/nhi-edp-stgs-eml/).
Dokładny URL, SHA-256, wydanie i zakres stron są w `configs/knowledge.yaml`.
Strona 2 PDF zezwala na kopiowanie i adaptację do zastosowań niezarobkowych.
Indeks obejmuje strony PDF 49–706 (rozdziały kliniczne 1–22 wraz z ich
bibliografią); pomija wstęp, globalny spis treści i dodatki administracyjne.
Korpus ma kontekst południowoafrykański, nie amerykański; jest to ograniczenie
porównania z ACI-Bench, a nie założenie równoważności zaleceń klinicznych.
Źródło dobrano ze względu na zakres POZ, bez dostrajania do wyników test1.

## Metryki

ROUGE-1/2/L (precision, recall, F1) obliczamy osobno dla czterech sekcji.
Średnią ważymy liczbą tokenów **sekcji referencyjnej** po normalizacji.
Główna miara `R = (ROUGE-1 F1 + ROUGE-2 F1 + ROUGE-L F1) / 3`.
ROUGE-1 recall służy dodatkowo do testu niegorszości.

Normalizacja usuwa rozpoznane nagłówki, tokeny specjalne i frazę
`Not mentioned in the transcript`; stosuje małe litery i angielski stemming.
Parser obsługuje nagłówki generatora oraz odpowiedniki w referencjach ACI-Bench.
Puste odpowiedzi i pełne odmowy są raportowane oddzielnie i wykluczane.
Awaria techniczna jest odrębną kategorią. Średnia konsultacji wymaga trzech
ocenianych odpowiedzi; nie zastępujemy jej średnią z dwóch ziaren.

- PB1: jednostronny test permutacyjny R, B–A.
- PB2: jednostronny test t dla różnic ROUGE-1 recall B–A, próg −0,05.
- PB3: jednostronny test permutacyjny R, B–C.

Korekta Holma obejmuje rodzinę trzech testów. Bootstrap percentylowy 95%
losuje całe sparowane konsultacje. ROUGE mierzy podobieństwo leksykalne,
a nie poprawność kliniczną czy halucynacje.
Szczegóły decyzji nieokreślonych w sprawozdaniu: `docs/PROTOCOL.md`.

## Instalacja i wykonanie

Zachowane 240 notatek (120 A i 120 B) znajduje się w `outputs/report-v7`.
Źródłowa kopia wraz z planem i środowiskiem jest w `outputs/historical-ab`;
nie usuwaj jej podczas czyszczenia wyników. `configs/reuse.yaml` wskazuje tę
kopię, a pipeline sprawdza jej sumy kontrolne, parametry generatora i pełne
prompty przed importem. Historyczny wariant C (reguły RAG) jest mapowany na
obecny B; historyczny B ze stałymi regułami nie jest importowany.
Wspólny prompt zachowuje historyczne brzmienie, również dla wiedzy medycznej C
(blok kontekstu nadal nazywa się `summarisation_rules`). Oryginalne etykiety,
identyfikatory i wyniki retrievalu pozostają w metadanych pochodzenia.

`python -m src.pipeline run` wykorzysta zachowane A/B, wygeneruje brakujące
120 notatek C i obliczy metryki oraz statystyki. Nie trzeba ręcznie łączyć plików.
Przed ukończeniem C plik `metrics.csv` zawiera tylko dostępne A/B; pełne
porównania trzech wariantów wymagają zakończenia generowania C.

W katalogu `aci-rules-rag`, w aktywnym środowisku Python 3.11, wystarczą
**dwa polecenia** — instalacja jednorazowo, potem uruchomienie eksperymentu:

```bash
python -m pip install -r requirements.txt
python -m src.pipeline run
```

`run` sam pobiera oficjalne ACI-Bench w przypiętej wersji oraz podręcznik,
przygotowuje dane, sprawdza tokenizery, buduje oba indeksy, dobiera kontekst,
sprawdza budżety, generuje notatki i oblicza ROUGE/R oraz analizę PB1–PB3.
Do generowania wymagana jest karta NVIDIA z CUDA zgodna z konfiguracją.
Pierwsze przygotowanie wymaga dostępu do sieci na pobranie źródeł i modeli.

Po przerwaniu powtórz **to samo polecenie**. Pipeline pomija niezmienione,
ukończone etapy, a generator wznawia brakujące zadania. Błąd zatrzymuje potok
przed następnym etapem. Szczegółowe logi etapów są w `.pipeline/*.log`
w katalogu wyników; terminal pokazuje krótki postęp. Istniejący checkout
danych nie jest resetowany.

Dwa polecenia pomocnicze, jeśli potrzebujesz tylko części pracy:

```bash
python -m src.pipeline prepare   # przygotowanie i plan, bez generowania
python -m src.pipeline evaluate  # ocena istniejących notatek i statystyka na CPU
```

Sama ocena wymaga tylko `requirements.evaluation.txt`.
Opcjonalny benchmark GPU włączysz przez `python -m src.pipeline run --benchmark`.
Katalog wyników pochodzi z `configs/experiment.yaml`; można go wskazać przez
`--output`. Wszystkie etapy pipeline używają wtedy tego samego katalogu.
Osobne moduły pozostają dostępne do diagnostyki, ale nie trzeba ich wywoływać
w zwykłym przebiegu.

Wyniki nowej metody trafiają do `outputs/report-v7/`: `generations.jsonl`,
`metrics.csv`, `consultation_means.csv`, `macro_means.csv`, `statistics.json`
i `missingness.json`. W rekordach generacji zapisujemy wersję protokołu.
```bash
python -m pytest -q
```

Testy obejmują syntetyczne dane i atrapę generowania, nie stanowią wykonania
badania klinicznego.
