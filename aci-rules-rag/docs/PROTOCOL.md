# Protokół badawczy — wersja 7

Metoda odpowiada rozdziałom 3–4 sprawozdania. Rozdział 5 nie jest źródłem
wymagań tej aktualizacji. Szczegóły poniżej doprecyzowują niejednoznaczności
tekstu; należy opisać je w ostatecznym sprawozdaniu przed analizą test1.

## Dane i warianty

Oficjalne ACI-Bench: train/valid/test1/test2/test3 = 67/20/40/40/40.
Główna analiza obejmuje wyłącznie test1. Train/valid służą kontroli technicznej.
Referencje nie są przekazywane do generatora ani retrievera.
Dane zachowują Unicode NFC/LF, identyfikatory, wersję źródła i SHA-256.
Duplikaty wymagają kontroli; nie usuwamy ich automatycznie.

A: pusty kontekst. B: cztery kontekstowe reguły z 60 (12 ogólnych, 48
szczegółowych). C: cztery fragmenty osobnego podręcznika medycyny POZ.
Angielski prompt, model, szablon rozmowy,
transkrypcja i parametry generowania są wspólne dla A/B/C. Źródło wiedzy
nie uprawnia do dopisywania nieudokumentowanych faktów o pacjencie.

Podręcznik: National Department of Health, South Africa, *Standard Treatment
Guidelines and Essential Medicines List — Primary Healthcare Level*, wydanie
2024, aktualizacja wrzesień 2026. Źródło i zakres stron zamrożono w
`configs/knowledge.yaml`; kod weryfikuje SHA-256 PDF. Reprodukcja i adaptacja
na potrzeby niezarobkowe są dozwolone na stronie 2 PDF. Materiał ma regionalny
kontekst RPA; nie zakładamy równoważności z amerykańską praktyką kliniczną.

## Wyszukiwanie i generowanie

`sentence-transformers/all-MiniLM-L6-v2`, przypięta rewizja. Rozmowa dzielona
jest na 128 podtokenów treści z nakładaniem 32. Wektory jednostkowe;
wynik kandydata = maksimum cosinusa po oknach rozmowy. Top-4, remisy według
rosnącego ID, okna remisujące rozstrzyga najwcześniejsze okno.

Dla C fragmenty podręcznika również mają do 128 podtokenów i nakładanie 32,
bez przekraczania granic stron. Zachowane są strona i zakres tokenów.
Wyszukiwanie B/C używa tej samej konfiguracji, funkcji rankingu i kodowania
okien. Korpus C obejmuje wszystkie rozdziały kliniczne 1–22 (PDF 49–706),
wraz z lokalnymi spisami i bibliografią, bez dobierania rozdziałów do test1.
Ekstrakcja PDF usuwa samodzielne numery stron. Tabele są liniowym tekstem;
nie są interpretowane jako struktury kliniczne. To ograniczenie korpusu.

Generator Qwen2.5-3B-Instruct, wspólna rewizja modelu i tokenizera, bez
fine-tuningu. NF4, podwójna kwantyzacja, bfloat16, cuda:0, batch=1;
do_sample=true, temperature=0.2, top_p=0.9, top_k=0, repetition_penalty=1.
8192 tokeny łącznie, w tym 7168 wejścia i 1024 odpowiedzi. Bez przycinania.
Przekroczenie limitu w dowolnym wariancie wyklucza konsultację ze wszystkich.
Ponad **25%** takich wykluczeń blokuje przebieg (dokładnie 25% jest dozwolone).
Ziarna 17/42/2026, kolejność 31415, resampling 20261021. Do 360 notatek.
Awaria infrastruktury: do trzech prób, identyczne wejście i ziarno;
problemy treści nie powodują ponowienia. Wznowienie nie zmienia ukończonych zadań.

## Ocena sekcyjna

`rouge-score==0.1.2`, `use_stemmer=True`, ROUGE-1/2/L; nie ROUGE-Lsum.
Cztery sekcje: History, Examination, Results, Assessment and plan.
Aliasowanie obejmuje m.in. HPI/Chief complaint/Review of systems → History,
Physical exam/Vitals → Examination, Objective results → Results oraz
Assessment/Plan/Instructions → Assessment and plan.
Pełna lista i deterministyczna normalizacja: `src/note_sections.py`.

Nagłówki rozpoznajemy jako osobne linie albo prefiksy zakończone dwukropkiem,
także w Markdown. Łączymy powtarzające się sekcje. Brakujące sekcje są puste;
tekst bez rozpoznanego nagłówka trafia do History (także wstęp przed nagłówkiem).
Nieznane podnagłówki pozostają tekstem. Usuwamy tokeny specjalne oraz dokładną
frazę `Not mentioned in the transcript`, ujednolicamy małe litery i białe znaki.
Następnie stosujemy tokenizację ROUGE ze stemmingiem Portera.

Waga sekcji = liczba tokenów **referencji** w tej sekcji / liczba tokenów
całej referencji po normalizacji. To doprecyzowanie nieokreślonego w PDF
sformułowania „ważona długością sekcji”; wagi nie zależą od wariantu ani od
długości generacji. Pusta sekcja referencji ma wagę zero. W konsekwencji
metryka nie karze treści dodanej wyłącznie do sekcji o zerowej wadze.
Referencja bez żadnej ocenianej treści jest błędem danych.

Raportujemy 9 wyników ROUGE i `R`, średnią trzech sekcyjnie ważonych F1.
Nie dodajemy niestandardowego wyniku do samych składowych ROUGE.
Nagłówki i placeholdery nie dostarczają punktów za wspólne tokeny.
ROUGE nie mierzy negacji, poprawności klinicznej ani halucynacji.

## Puste odpowiedzi, odmowy i braki

Pusta odpowiedź: brak znaków alfanumerycznych po usunięciu tokenów specjalnych.
Pełna odmowa: najwyżej 120 słów, rozpoznana fraza odmowy i brak merytorycznej
sekcji z rozpoznanym nagłówkiem. Lista fraz jest w `note_sections.py`.
To jawna heurystyka, która może pomijać nietypowe odmowy; nie jest oceną LLM.
Notatka z klinicznymi sekcjami i wstępnym zastrzeżeniem pozostaje oceniana.
Odpowiedź z samymi nagłówkami/placeholderami nie jest automatycznie odmową;
ma zerowe pokrycie wobec niepustej referencji.

Puste odpowiedzi i pełne odmowy mają brak metryk, są wyłączane z głównych
porównań i raportowane osobno dla każdego wariantu (liczba i udział wszystkich
zaplanowanych zadań). Awaria techniczna jest osobną kategorią; ponad 5%
awarii w dowolnym wariancie blokuje analizę główną. Wykluczenia treści nie są
awariami. Brak referencji nigdy nie staje się zerowym wynikiem.

Średnia wariantu w konsultacji wymaga wszystkich trzech ocenianych ziaren.
Grupy niekompletne są raportowane, a nie uśredniane po pozostałych ziarnach.
Makrośrednie opisowe dotyczą kompletnych grup każdego wariantu; testy i
przedziały różnic korzystają ze wspólnych kompletnych konsultacji A/B/C.
Wymagane są co najmniej dwie sparowane konsultacje.

## Hipotezy i statystyka

PB1: E[R_B − R_A] > 0; PB3: E[R_B − R_C] > 0. Sparowane jednostronne
permutacje średniej różnicy, 99999 losowań lub rozkład dokładny, jeśli mniejszy.
PB2: E[recall1_B − recall1_A] > −0.05. Jednostronny test t średniej sparowanych
różnic wobec −0.05; nie jest to test przewagi i nie dotyczy ROUGE-L.

Trzy p tworzą jedną rodzinę Holma (alfa 0.05). Przy zerowej wariancji różnic
PB2 jest niewykonalny: statistic/p_raw/p_holm=null, brak odrzucenia H0.
Nie zastępujemy testu inną procedurą. Aby nie zmniejszać rodziny Holma,
wewnętrznie rezerwujemy dla niego konserwatywne p=1 wyłącznie przy korekcie
pozostałych testów. Raport jawnie oznacza tę politykę i niewykonalność PB2.

Przedziały 95%: bootstrap percentylowy, 10000 losowań całych konsultacji,
parowanie zachowane, ziarno 20261021. Przedziały dwustronne, opisowe, bez
korekty wielokrotności. Raportujemy je także dla różnic pozostałych składowych.

## Wersjonowanie

Katalog przebiegu to `outputs/report-v7`. Ocena wymaga `protocol_version=7`,
a analiza `evaluation_method=section_rouge_v7`. Obsługiwane warianty to A/B/C.
Plan zapisuje prompty, wykluczenia, korpus, rankingi i parametry; zmiana korpusu
blokuje wznowienie. Kod nie uruchamia badania podczas testów.
# Ponowne wykorzystanie notatek A/B

Przebieg korzysta z 240 historycznych odpowiedzi: oryginalne A → A,
oryginalne C (top-4 reguły RAG) → B. Stare B ze stałymi regułami nie jest
częścią tego importu. Treści odpowiedzi pozostają niezmienione.
Import wymaga zgodności pełnego promptu, uporządkowanych reguł, tokenów,
ziaren, modelu, parametrów generowania i rewizji danych. Wspólny prompt
zachowuje historyczne brzmienie także dla C. Jego blok `summarisation_rules`
w C zawiera fragmenty podręcznika; nazwa bloku jest ograniczeniem interpretacji.
Oryginalny plan, środowisko i sumy kontrolne przechowuje `outputs/historical-ab`.
Pole `protocol_version: 7` importowanych rekordów określa docelowy protokół
analizy; `provenance` ujawnia historyczne pochodzenie generacji. Nie oznacza
ponownego wygenerowania odpowiedzi. Import nie wymaga identycznych liczb
zmiennoprzecinkowych podobieństwa, jeśli pełne prompty i reguły są identyczne;
oryginalne wyniki podobieństwa są zachowane w `provenance`.
