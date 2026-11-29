# Implementacja — protokół sprawozdania v7

## Potok

1. `prepare_data`: oficjalne konsultacje i osobne referencje ACI-Bench.
2. `fetch_knowledge`: pobranie podręcznika POZ z przypiętym SHA-256.
3. `build_index`: indeks 60 reguł; `build_knowledge`: osobny indeks stron
   podręcznika, z metadanymi pochodzenia i 128-tokenowymi fragmentami.
4. `retrieve_rules`: wspólny mechanizm dla obu indeksów, niezależne rankingi.
5. `generate_notes plan/run`: A bez kontekstu, B reguły top-4, C wiedza top-4.
6. `compute_metrics`: klasyfikacja odpowiedzi, dopasowanie sekcji, ważone ROUGE/R.
7. `aggregate_results`: średnie po trzech ziarnach, potem po konsultacjach,
   PB1/PB2/PB3, Holm, bootstrap, raport wykluczeń.

Instrukcja wykonania: `README.md`. Pełne definicje: `PROTOCOL.md`.

## Dane wyjściowe

Nowe wyniki: `outputs/report-v7/`. `generations.jsonl` zawiera
`protocol_version=7`, `context_kind`, `retrieved_rules`, `retrieved_knowledge`,
wyniki podobieństwa, prompt, ziarno i odpowiedź. Wariant B ma identyfikatory
reguł, C — identyfikatory fragmentów wiedzy. Identyfikatory K zachowują stronę
PDF i numer okna; indeks przechowuje również granice tokenów i źródło.

Wewnętrzny ranker zachowuje pole `rule_id` także dla fragmentów wiedzy,
aby oba korpusy korzystały z dokładnie tej samej funkcji. W rekordach zadań
rozróżnienie jest jawne; korpus wiedzy nie podlega walidatorowi 60 reguł.

`metrics.csv`: identyfikatory, status techniczny, `response_kind`,
`evaluation_method=section_rouge_v7`, 9 składowych ROUGE i `R`.
Rodzaje odpowiedzi: `note`, `empty`, `refusal`, `technical_failure`.
Tylko `note` otrzymuje wyniki. Pusta odpowiedź/odmowa nie ma zerowych metryk.

`consultation_means.csv`: kompletne trzy oceniane powtórzenia;
`macro_means.csv`: opisowe średnie i liczebności dla każdego wariantu;
`missingness.json`: awarie techniczne, wykluczenia treści i niekompletne grupy;
`statistics.json`: trzy testy, p surowe/skorygowane, bootstrap i opisowe różnice.
Niewykonalny test PB2 ma pola null oraz status `undefined_zero_variance`.

## Normalizacja i interpretacja

Nagłówki kanoniczne i aliasy są w `note_sections.py`. Dopasowanie jest
liniowe, deterministyczne, bez LLM. Wagi pochodzą z liczby tokenów referencji
po tokenizacji `rouge-score` ze stemmingiem. `R` jest średnią ważonych F1.
Brak sekcji nie zmienia mianownika referencyjnego. Treść w sekcji bez treści
referencyjnej ma wagę zero; metoda nie jest miarą bezpieczeństwa klinicznego.
Heurystyka odmowy jest ograniczona do krótkich odpowiedzi (<=120 słów).

## Odtwarzalność

Konfiguracja korpusu obejmuje URL, autora, wydanie, datę pobrania, stronę
licencji, SHA-256 i zakres stron. Pobieranie nie nadpisuje innego PDF.
Plan sprawdza manifesty obu rankingów i zgodność konfiguracji retrievalu.
Wznowienie weryfikuje zadania, modele, parametry i odciski korpusów.

Analiza przyjmuje wyłącznie wyniki `section_rouge_v7` i warianty A/B/C.
Zależności są opisane w `requirements.txt`, `requirements.evaluation.txt`
i `requirements.corpus.txt`. Docker korzysta z aktualnego zestawu zależności.
Skrypt `verify_environment.py` zapisuje wersje zweryfikowanego środowiska
w `data/manifests/requirements.snapshot.txt` oraz raport JSON.

## Weryfikacja

Testy sprawdzają niezależnie ważenie sekcji i wzór R, zamianę sekcji,
aliasy, placeholdery, odmowy, zgodność testu niegorszości ze SciPy,
rodzinę Holma, zerową wariancję, odrębne korpusy B/C, wspólne wykluczenia,
kontrolę źródła oraz syntetyczny potok generowanie → ocena → statystyka.
Testy nie pobierają wag pełnego generatora i nie wykonują eksperymentu test1.

## Wspólne uruchamianie

`python -m src.pipeline run` wykonuje cały potok. `prepare` kończy na planie,
a `evaluate` uruchamia wyłącznie ocenę i statystykę, bez pobierania modeli
ani przygotowania danych. `run --benchmark` opcjonalnie dodaje pomiar GPU.
Pipeline uruchamia moduły tym samym interpreterem i z katalogu projektu,
bez składania poleceń powłoki. Ścieżka `--output` jest przekazywana wszystkim
etapom; indeksy i rankingi znajdują się w katalogu danego przebiegu.

Pobranie danych następuje tylko przy braku katalogu. Dla istniejących danych
weryfikujemy oficjalny origin oraz commit z konfiguracji, bez resetowania
checkoutu. Importer nadal weryfikuje integralność danych. Książka zachowuje
kontrolę SHA-256. Każde przygotowanie ponownie sprawdza dane i budżety.

Szczegółowe wyjście modułów trafia do `.pipeline/*.log`, a terminal pokazuje
status etapu i ścieżkę logu w przypadku błędu.

Pliki `.pipeline/*.json` w katalogu wyników zapisują stan etapów oraz hashe
wejść, kodu i wyników. Indeksowanie, retrieval, generowanie i analiza są
pomijane tylko przy zgodności tych podpisów i obecności kompletu wyników.
Weryfikacja generowania obejmuje również wszystkie pliki zadań. Błąd nie
jest zapisywany jako sukces. Ponowienie tego samego polecenia wznawia potok;
częściowo wykonane generowanie korzysta z istniejącego mechanizmu wznowień.
Nie uruchamiaj dwóch procesów zapisujących do jednego katalogu przebiegu.
