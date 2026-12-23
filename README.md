# jepalab

Stanowisko do eksperymentów z kolapsem reprezentacji w JEPA: syntetyczny świat ze znanymi
czynnikami, mały model świata i dwadzieścia eksperymentów.

**Stan:** eksperymenty 1–14 zostały uruchomione, a ich wyniki są w `results*/`. Wnioski z nich i
dalszy plan są w `PLAN_BADAN.md`. Eksperymenty 15–18, 21 i 23 są pierwszą częścią tego planu
(numery 19, 20, 22, 24 i 25 czekają na ich wyniki). Ich kod przeszedł test dymny na GPU Apple (MPS),
ale żaden run pełnej długości jeszcze nie powstał. Na karcie NVIDIA pierwszym krokiem powinien być
test dymny (`--smoke`).
Hiperparametry są wartościami startowymi z literatury i nie były strojone.

## Szybki start

```bash
cd jepa                                      # katalog repozytorium
uv sync                                      # raz: Python 3.12, PyTorch, torchvision
uv run --group play python -m jepalab.play   # obejrzyj świat i posteruj agentem (okno)
uv run python -m jepalab.run exp1 --list     # warunki eksperymentu
uv run python -m jepalab.run exp1 --smoke    # kilka kroków na warunek: czy wszystko działa
uv run python -m jepalab.run exp1 --seeds 0  # pilot na jednym seedzie
uv run python -m jepalab.report exp1         # tabela: średnia ± 95% CI po seedach
```

## Podgląd i ręczne sterowanie

```bash
uv run --group play python -m jepalab.play                          # czysty świat z eksperymentu 1
uv run --group play python -m jepalab.play --list                   # lista światów i ich klawiszy
uv run --group play python -m jepalab.play --world exp2/walls       # start w wybranym świecie
uv run --group play python -m jepalab.play --world exp3/high --episode 0   # epizody tak krótkie jak w uczeniu
uv run --group play python -m jepalab.play --world exp1/static --set bg_strength=0.3 size=64
uv run --group play python -m jepalab.play --world exp12/wallsego   # kamera podąża za agentem
uv run --group play python -m jepalab.play --world exp17/staticego-wander   # kamera błądzi sama
```

Skrypt otwiera okno z dwoma panelami. Lewy pokazuje obserwację dokładnie taką, jaką dostaje
enkoder (piksel w piksel, tylko powiększoną). Prawy pokazuje prawdziwy stan: położenia obiektów z
podpisami, ścianę z drzwiami, ramkę, której obiekty nie opuszczają, oraz żółtą linię od agenta do
celu nagrody (nagroda to minus długość tej linii). Pod panelami są liczby: akcja, nagroda,
położenia. Światy pod klawiszami cyfr są czytane z definicji eksperymentów, więc są dokładnie tymi,
na których uczą się modele. Agent porusza się tą samą funkcją kroku co w danych treningowych, a
obraz rysuje ten sam renderer.

| Klawisz | Działanie |
|---|---|
| strzałki lub WASD | ruch agenta (z Shift: małe kroki) |
| przytrzymany lewy przycisk myszy | agent idzie w stronę wskaźnika |
| Spacja | pauza; w pauzie strzałka, kliknięcie albo N przesuwa świat o jeden krok |
| R | nowy epizod |
| `+`, `-` | szybciej, wolniej |
| 1–9, 0, Tab | światy eksperymentów: `exp1/clean`, `exp1/static`, `exp2/moving`, `exp2/walls`, `exp3/low`, `exp3/mid`, `exp3/high`, `exp4/ou`, `exp4/ou_static`, `exp4/agent`; Tab przechodzi do następnego, także do światów bez własnej cyfry (`exp9/full`, `exp9/noslow`, `exp11/walls-value-door`, `exp11/wallsbg`, `exp11/wallsbg-value-door`, `exp12/staticego`, `exp12/wallsego`, `exp13/traps`, `exp14/moving-agentbig`, `exp14/moving-distractorbig`, `exp17/staticego-*`, `exp18/moving2`, `exp21/walls-value-sparse`) |
| B | tło: brak, statyczne, zmienne |
| M, X, L, O | włącz lub wyłącz: ruchomy dystraktor, obiekt losowy, ścianę, obiekty OU |
| E | kamera: nieruchoma, podążająca za agentem, podążająca w połowie, błądząca sama |
| G | nagroda: odległość od środka, od obiektu losowego albo od drzwi |
| V | zakres jasności: od 0 do 1 albo od −1 do 2 (tło wychodzi poza zakres 0–1) |
| P | zrzut okna do `results/play/` |
| H, Esc | ukryj pomoc; wyjdź |

Opcje: `--world NAZWA` (pełna nazwa albo sama końcówka, np. `walls`), `--set klucz=wartość …`
(pola świata, np. `bg_strength`, `stoch_sigma`, `door_half`, `size`; dotyczy świata startowego),
`--episode N` (długość epizodu w klatkach, domyślnie 400; `0` zostawia długość z eksperymentu, czyli
16 lub 24 klatki), `--rate` (kroki świata na sekundę, domyślnie 8), `--panel` (bok panelu w
pikselach), `--seed`.

Wszystko poza agentem (dystraktor, obiekt losowy, obiekty OU, tło) idzie po trajektorii wylosowanej
na początku epizodu przez ten sam kod, który tworzy dane treningowe. W światach `exp4/ou`,
`exp4/ou_static`, `exp9/full` i `exp9/noslow` nie ma agenta, więc można tylko patrzeć. Eksperymenty
6–8 i 10 używają światów z eksperymentów 1 i 2. Świat, który różni się od wcześniejszego tylko
nagrodą albo rozmiarem kropki, nosi pełną nazwę swojego warunku (np. `exp11/walls-value-door`).
Przy kamerze podążającej za agentem lewy panel pokazuje to, co dostaje enkoder: agent stoi w środku,
a arena przesuwa się pod nim; prawy panel pokazuje arenę jak zawsze. Podgląd wymaga ekranu i
biblioteki pygame, której same eksperymenty nie używają, stąd `--group play`.

## Komendy do uruchomienia eksperymentów

Wszystkie polecenia uruchamia się z katalogu projektu, po jednorazowym `uv sync`. Każde polecenie
`run` można przerwać i puścić ponownie: gotowe runy są pomijane. Gotowy run jest pomijany tylko
wtedy, gdy powstał z tą samą konfiguracją. Jeśli w katalogu leży wynik o innej konfiguracji (inne
`--steps` lub `--set`, albo zmienione od tamtej pory wartości domyślne), run nie jest ani pomijany,
ani nadpisywany: siatka zgłasza to na początku i na końcu, a decyzję podejmuje się przez `--force`
(zastąp) albo `--out` (osobny katalog).

### Test dymny wszystkiego

```bash
for e in exp1 exp2 exp3 exp4 exp5 exp6 exp7 exp8 exp9 exp10 exp11 exp12 exp13 exp14 exp15 exp16 exp17 exp18 exp21 exp23; do uv run python -m jepalab.run $e --smoke; done
for e in exp15 exp16 exp17 exp18 exp21 exp23; do uv run python -m jepalab.run $e --smoke; done   # tylko nowe eksperymenty
```

Każdy warunek robi kilka kroków, a wyniki trafiają do `results/_smoke/`. Test dymny eksperymentu 5
pobiera CIFAR-10 (ok. 170 MB).

### Eksperyment 1: kotwice kontra regularyzator

```bash
uv run python -m jepalab.run exp1 --smoke        # test dymny
uv run python -m jepalab.run exp1 --seeds 0      # pilot: 26 runów
uv run python -m jepalab.run exp1                # całość: seedy 0 1 2, 78 runów
uv run python -m jepalab.report exp1             # tabela wyników
```

### Eksperyment 2: adaptacja

```bash
uv run python -m jepalab.run exp2 --smoke
uv run python -m jepalab.run exp2 --seeds 0      # pilot: 27 runów
uv run python -m jepalab.run exp2                # całość: 81 runów
uv run python -m jepalab.report exp2
```

### Eksperyment 3: niepewność

```bash
uv run python -m jepalab.run exp3 --smoke
uv run python -m jepalab.run exp3 --seeds 0      # pilot: 27 runów
uv run python -m jepalab.run exp3                # całość: 81 runów
uv run python -m jepalab.report exp3
```

### Eksperyment 4: hierarchiczne przewidywanie reprezentacji

```bash
uv run python -m jepalab.run exp4 --smoke
uv run python -m jepalab.run exp4 --seeds 0      # pilot: 20 runów
uv run python -m jepalab.run exp4                # całość: 60 runów
uv run python -m jepalab.run exp4 --extras       # jak wyżej plus 8 warunków dodatkowych (razem 84 runy)
uv run python -m jepalab.report exp4             # każda głowica w osobnym wierszu
uv run python -m jepalab.report exp4 --metrics 'future_r2/*' 'cka/*' --long
uv run python -m jepalab.report exp4 --metrics 'sens/*' 'within_r2/*'
```

### Eksperyment 5: regularyzacja każdej warstwy (CIFAR-10)

```bash
uv run python -m jepalab.run exp5 --smoke
uv run python -m jepalab.run exp5 --seeds 0      # pilot: 3 runy po 50 epok
uv run python -m jepalab.run exp5                # całość: 9 runów
uv run python -m jepalab.run exp5 --set epochs=100 --out results_100ep   # dłuższy wariant, osobny katalog
uv run python -m jepalab.report exp5
```

### Eksperyment 6: wczesny wyścig

```bash
uv run python -m jepalab.run exp6 --smoke
uv run python -m jepalab.run exp6 --seeds 0 1 2 3                        # całość: 32 runy, ok. 2 h 15 min
uv run python -m jepalab.run exp6 --seeds 0 1 2 3 --only moving-repeat   # sama powtórka exp2: 4 runy
uv run python -m jepalab.report exp6 --per-seed                          # każdy run w osobnym wierszu
```

### Eksperyment 7: kiedy kotwica działa

```bash
uv run python -m jepalab.run exp7 --smoke
uv run python -m jepalab.run exp7 --only 'static-*' --seeds 0 1   # wersja krótka, część 1: 10 runów
uv run python -m jepalab.run exp7 --only 'moving-*' --seeds 1 3   # część 2: seedy, na których w exp2 wygrał dystraktor
uv run python -m jepalab.run exp7 --seeds 0 1 2 3                 # całość: 40 runów, ok. 2 h 50 min
uv run python -m jepalab.report exp7 --per-seed
```

### Eksperyment 8: częściowa adaptacja

```bash
uv run python -m jepalab.run exp8 --smoke
uv run python -m jepalab.run exp8 --seeds 0 1                     # 12 runów, ok. 50 min
uv run python -m jepalab.report exp8
```

### Eksperyment 9: horyzont jako filtr

```bash
uv run python -m jepalab.run exp9 --smoke
uv run python -m jepalab.run exp9 --seeds 0                       # 12 runów, ok. 70 min
uv run python -m jepalab.report exp9 --only '*:h0*' --metrics 'sens/*' 'lin_r2/*' rankme
```

### Eksperyment 10: kształt kary

```bash
uv run python -m jepalab.run exp10 --smoke
uv run python -m jepalab.run exp10 --seeds 0 1                     # 20 runów, ok. 1 h 20 min
uv run python -m jepalab.run exp10 --seeds 0 1 --only 'static-*'   # sama część ze statycznym tłem: 12 runów
uv run python -m jepalab.report exp10 --per-seed

# Dopiero gdy kotwice zadziałają przy `var`, a nie przy `vicreg`: człon kowariancji o sile zbliżonej
# do SIGReg (6 runów, osobny katalog; uzasadnienie w opisie eksperymentu)
uv run python -m jepalab.run exp10 --seeds 0 1 --only 'static-vicreg-*' --set cov_w=0.2 --out results_cov02
uv run python -m jepalab.report exp10 --per-seed --out results_cov02
```

### Eksperyment 11: ściana, czyli rzecz nieruchoma, ale ważna

```bash
uv run python -m jepalab.run exp11 --smoke
uv run python -m jepalab.run exp11 --seeds 0 1                     # 20 runów, ok. 1 h 25 min
uv run python -m jepalab.report exp11
uv run python -m jepalab.report exp11 --only '*-split' --metrics 'part_sens/*' 'part_lin_r2/*'   # co trzyma każdy z dwóch kodów
uv run python -m jepalab.planning                                  # sufit planera: model idealny i model nieznający ściany
```

### Eksperyment 12: ruchoma kamera

```bash
uv run python -m jepalab.run exp12 --smoke
uv run python -m jepalab.run exp12 --seeds 0 1                     # 12 runów, ok. 50 min
uv run python -m jepalab.report exp12
```

### Eksperyment 13: wszystkie pułapki naraz

```bash
uv run python -m jepalab.run exp13 --smoke
uv run python -m jepalab.run exp13 --seeds 0 1                     # 14 runów, ok. 1 h
uv run python -m jepalab.report exp13 --per-seed
```

### Eksperyment 14: wyścig przy zmienionych rozmiarach kropek

```bash
uv run python -m jepalab.run exp14 --smoke
uv run python -m jepalab.run exp14 --seeds 0 1 2 3                 # 8 runów, ok. 40 min
uv run python -m jepalab.report exp14 --per-seed
```

### Eksperymenty 15–18, 21 i 23: pierwsza część planu

Kolejność od najważniejszych. Razem 104 runy, ok. 7,5 godziny.

```bash
for e in exp15 exp16 exp17 exp18 exp21 exp23; do uv run python -m jepalab.run $e --smoke; done   # najpierw test dymny

uv run python -m jepalab.run exp15 --seeds 1 3 5 11 --only 'moving-*'   # 12 runów: seedy, na których w exp2 wygrał dystraktor
uv run python -m jepalab.run exp15 --seeds 0 1 2 3 --only 'static-*'    # 8 runów
uv run python -m jepalab.run exp16 --seeds 0 1 2 3                      # 24 runy
uv run python -m jepalab.run exp18 --seeds 0 1 2 3                      # 16 runów
uv run python -m jepalab.run exp17 --seeds 0 1 2 3                      # 16 runów
uv run python -m jepalab.run exp21 --seeds 0 1 2 3                      # 20 runów
uv run python -m jepalab.run exp23 --seeds 0 1 2 3                      # 8 runów

for e in exp15 exp16 exp17 exp18 exp21 exp23; do uv run python -m jepalab.report $e --per-seed; done
```

### Wybrane warunki

```bash
uv run python -m jepalab.run exp1 --only static-sigreg-idm --seeds 0   # jeden warunek
uv run python -m jepalab.run exp1 --only 'static-*'                    # jeden świat
uv run python -m jepalab.run exp2 --skip '*-ctrl_*'                    # bez kontroli
uv run python -m jepalab.run exp1 --steps 2000 --out results_short     # krótsze uczenie, osobny katalog
```

### Długie przebiegi (noc, zamknięty terminal)

```bash
mkdir -p results
nohup caffeinate -is uv run python -m jepalab.run exp1 > results/exp1.console.log 2>&1 &
tail -f results/exp1/run.log                     # podgląd postępu; Ctrl+C kończy tylko podgląd
```

- `nohup … &` sprawia, że przebieg trwa po zamknięciu terminala.
- `caffeinate -is` nie pozwala Macowi zasnąć na czas przebiegu (pełna ochrona tylko na zasilaczu;
  na Linuksie ten człon trzeba pominąć).
- `results/exp1.console.log` to surowa kopia całego wyjścia procesu, także komunikatów spoza
  Pythona. Właściwy log z datami jest w `results/exp1/run.log`.
- Zatrzymanie: `pkill -f 'jepalab.run exp1'`. Gotowe runy zostają, a to samo polecenie wznawia siatkę.

Wszystkie eksperymenty na świecie syntetycznym po kolei, na jednym seedzie:

```bash
mkdir -p results
nohup caffeinate -is sh -c 'for e in exp1 exp2 exp3 exp4; do uv run python -m jepalab.run $e --seeds 0; done' \
  > results/all.console.log 2>&1 &
```

## Co zostaje na dysku

Nic istotnego nie istnieje tylko w terminalu.

| Plik | Zawartość |
|---|---|
| `results/<exp>/run.log` | wszystko, co wypisała siatka, z datą i godziną, dopisywane przy każdym uruchomieniu: polecenie, urządzenie, wersje, postęp każdego runu (strata i jej składniki co 200 kroków; efektywny rząd, a w modelu płaskim także udziały składników obrazu w kodzie, co 500 kroków), jednolinijkowy wynik runu, błędy i ostrzeżenia Pythona |
| `results/<exp>/<warunek>/seed<k>.json` | pełny wynik runu: konfiguracja, metryki, historia strat (`history`, a dla fazy wstępnej i dla predyktora dotrenowanego po fakcie `prime_history` i `posthoc_history`), przebieg efektywnego rzędu i udziałów składników w trakcie uczenia (`track`), czas uczenia, urządzenie, polecenie, wersje, czas startu i końca |
| `results/<exp>/<warunek>/seed<k>.log` | linie tego jednego runu; zostają także wtedy, gdy run zostanie przerwany w połowie |
| `results/<exp>/<warunek>/seed<k>.error.txt` | traceback, jeśli run rzucił wyjątek (pozostałe runy lecą dalej) |
| `results/<exp>/<warunek>/seed<k>.json.stale` | starszy wynik odsunięty na bok, gdy ponowny run (`--force`) się nie powiódł; raport go nie czyta |
| `weights/<katalog wyników>/<exp>/<warunek>/seed<k>.pt` | wagi modelu płaskiego po uczeniu (ok. 7 MB na run), z konfiguracją. Leżą obok wyników, a nie w nich, i git je pomija. `flat.load_flat(ścieżka, urządzenie)` zwraca gotowy model, więc nową miarę da się policzyć bez ponownego uczenia |
| `results/<exp>/report.md`, `report.csv` | ostatnio wydrukowana tabela oraz komplet metryk wszystkich wierszy (średnia, CI, liczba seedów); zapisuje je każde wywołanie `jepalab.report` |
| `results/<exp>/report_seeds.md`, `report_seeds.csv` | to samo w układzie `--per-seed`: każdy run w osobnym wierszu |
| `results/_smoke/…` | to samo dla testów dymnych |
| `results/play/*.png` | zrzuty okna z podglądu (klawisz P) |

Pliki są zapisywane i opróżniane z bufora po każdej linii, a plik JSON powstaje w całości albo
wcale. Nie są zapisywane: wagi modeli hierarchicznych i CIFAR (eksperymenty 4, 5 i 9), wagi runów
sprzed eksperymentu 15 oraz częściowy stan runu. Run przerwany w połowie zostawia tylko swój log i
przy wznowieniu liczy się od początku.

`--quiet` ukrywa linie postępu w terminalu, ale w plikach zostają.

Przebieg `track` w modelu płaskim powstaje na stałym zestawie 64 epizodów: co `track_every` kroków
enkoder koduje je bez zmian oraz po podmianie każdego składnika obrazu z osobna, z czego liczone są
`rankme`, `total_std` i udziały `sens/<składnik>` (te same co w pomiarze końcowym, tylko na mniejszej
próbie). Wiersz kroku 0 opisuje sieć przed pierwszą aktualizacją przebiegu właściwego; w runie z
fazą wstępną poprzedzają go wiersze o numerach ujemnych. Eksperymenty 6–8 i od 10
zapisują gęściej (co 10, 50 albo 100 kroków). Przy regularyzatorze na dwóch kodach (`reg_mode=split`)
wiersz ma też udziały liczone osobno w każdym kodzie (`part_sens`). Plik JSON trzyma wszystkie
wiersze, a log pokazuje je najwyżej tak często jak straty. Wyniki sprzed tej zmiany mają w `track`
tylko rząd i skalę.

## Urządzenie

`--device auto` (domyślnie) wybiera kolejno: kartę NVIDIA (CUDA), GPU Apple (MPS), CPU.
`--device cuda|mps|cpu` wymusza urządzenie.

| Urządzenie | Co jest włączone |
|---|---|
| CUDA | float32 bez TF32; dane generowane od razu na GPU; `cudnn.benchmark`; `channels_last` w eksperymencie 5 (ResNet) |
| MPS | float32; dane generowane od razu na GPU; liczby czytane z GPU raz na przedział logowania; algebra liniowa float64 (sondy, rząd) liczona na CPU, bo MPS nie ma float64; operatory nieobsługiwane przez MPS spadają na CPU (`PYTORCH_ENABLE_MPS_FALLBACK=1`) |
| CPU | bez dodatków |

Domyślnie wszystko liczy się w pełnym float32, na każdym urządzeniu. To świadomy wybór: eksperymenty
mierzą, jak blisko kolapsu jest reprezentacja, a zgrubna arytmetyka zaciera właśnie małe różnice
między embeddingami. Dzięki temu wyniki z różnych urządzeń są też porównywalne.

`--amp` włącza obniżoną precyzję dla szybkości: na CUDA autocast bfloat16 w konwolucjach (na
kartach Ampere i nowszych) oraz TF32, na MPS float16, jeśli dana wersja PyTorcha to obsługuje.
Pomiary końcowe są zawsze liczone w pełnej precyzji, ale samo uczenie przebiega wtedy inaczej,
więc runów z `--amp` i bez nie należy uśredniać razem (raport ostrzega, gdy seedy jednego warunku
pochodzą z różnych urządzeń lub precyzji). `--amp` ma sens głównie w eksperymencie 5.

## Stanowisko

**Świat (`world.py`).** Epizod to 16 klatek 32×32×3 (eksperyment 4: 24 klatki), generowanych w
locie na urządzeniu. Rozmiar zmienia `--set world.size=64`. Dostępne czynniki:

| Czynnik | Wygląd | Dynamika | Włącza |
|---|---|---|---|
| `agent` | biała kropka | przesunięcie o akcję 2D | `agent` (domyślnie) |
| `distractor` | cyjan | stała prędkość, odbicia od ścian | `distractor` |
| `stoch` | magenta | błądzenie losowe o kroku `stoch_sigma` | `stochastic` |
| `ou0…` | czerwony, zielony, niebieski, żółty | procesy OU o czasach dekorelacji `ou_taus` | `ou_taus` |
| `wall` | pionowa ściana z drzwiami | stała w epizodzie, blokuje agenta | `walls` |
| tło | szum 8×8 rozciągnięty na klatkę | `static`: jeden wzór na epizod; `changing`: nowy co klatkę | `background` |

Pola świata dodane dla eksperymentów 11–14 (przy wartościach domyślnych nic nie zmieniają, a
zapisane wcześniej wyniki są nadal rozpoznawane jako gotowe):

| Pole | Znaczenie |
|---|---|
| `egocentric` | kamera podąża za agentem: piksel (x, y) klatki pokazuje punkt areny (x, y) + pozycja agenta − 0,5. Agent stoi więc zawsze w środku klatki, a tło i ściana przesuwają się przeciwnie do jego ruchu. Arena jest o 0,25 jaśniejsza od tego, co poza nią, więc jej brzegi widać i z klatki da się odczytać, gdzie agent jest |
| `agent_radius`, `distractor_radius` | promień kropki agenta i dystraktora w pikselach obrazu 32×32 (domyślnie 1,3 i 2,0) |
| `reward=door` | nagroda to minus odległość agenta od środka drzwi w ścianie (obok `goal`: od środka areny, i `chase`: od obiektu losowego) |

Pola świata dodane dla eksperymentów 17 i 21 (też niczego nie zmieniają przy wartościach domyślnych):

| Pole | Znaczenie |
|---|---|
| `camera_gain` | tylko z `egocentric`: jaką część każdego ruchu agenta powtarza kamera. 1 = agent zawsze w środku, 0 = kamera nieruchoma |
| `camera=wander` | tylko z `egocentric`: kamera błądzi sama, krokami losowanymi tak jak akcje agenta, ale niezależnie od nich. Jej położenie jest wtedy czynnikiem świata (`camera`) i ma własne `sens` i `lin_r2` |
| `reward_reach` | tylko z `reward=door`: nagroda należy się dopiero w tej odległości od drzwi (1 w drzwiach, 0 na granicy i dalej); 0 = nagroda wszędzie |

Kamera podążająca za agentem ma ten sam kąt widzenia co nieruchoma, więc część areny bywa poza
kadrem: ściana jest niewidoczna w ok. 5% klatek (gdy agent stoi dalej niż 0,5 od niej), a drzwi w
całości w ok. 1%. Do przewidzenia najbliższego kroku to nie przeszkadza, bo ściana zatrzymuje tylko
agenta, który stoi najwyżej 0,08 od niej.

**Model (`models.py`, `flat.py`).** Enkoder CNN (ok. 1,4 mln parametrów, GroupNorm zamiast
BatchNorm, żeby statystyki batcha same nie przeciwdziałały kolapsowi) daje 64-wymiarowy embedding
klatki. Predyktor MLP przewiduje embedding następnej klatki z bieżącego i z akcji. Strata to
predykcja o krok, rollout od pierwszej klatki, regularyzator i opcjonalne kotwice.

Pola modelu płaskiego dodane dla eksperymentów 6–8 (przy wartościach domyślnych nic nie zmieniają):

| Pole | Znaczenie |
|---|---|
| `data_seed` | seed strumienia epizodów treningowych; −1 = seed runu |
| `noise_seed` | seed tego, co uczenie losuje po utworzeniu sieci, przede wszystkim losowych kierunków SIGReg; −1 = dalszy ciąg strumienia, z którego wylosowano wagi |
| `prime_steps` | długość fazy wstępnej przed przebiegiem właściwym, w której enkoder uczą same kotwice; 0 = brak |
| `prime_only` | kotwice działają tylko w fazie wstępnej, a w przebiegu właściwym już nie |
| `anchor_start` | krok przebiegu właściwego, w którym kotwice dochodzą do straty z pełną wagą, a optymalizator startuje od nowa; 0 = kotwice od początku |
| `reg_mode=mixed`, `reg_mix` | regularyzator jako suma członu po batchu (waga 1 − `reg_mix`) i członu wewnątrz epizodu (waga `reg_mix`) |
| `reg_mode=split` | dwa kody obok siebie: pierwsza połowa wymiarów dostaje człon po batchu, druga człon wewnątrz epizodu, oba z pełną wagą. Inaczej niż w `mixed`, oba człony nie działają na te same liczby. Predyktor czyta i przewiduje cały kod |

Pola modelu płaskiego dodane dla eksperymentów 15–23 (przy wartościach domyślnych nic nie zmieniają):

| Pole | Znaczenie |
|---|---|
| `reg_kind=visreg` | kara VISReg (arXiv 2606.02572): skala każdego wymiaru, kształt rozkładu na kodzie podzielonym przez jego odchylenia i środek, po równo. Zapisana według algorytmu 1 z pracy. `var_w` mnoży całość; z `reg_w` daje to wagę 1,6 wobec predykcji, blisko punktu startowego autorów (0,6 do 0,4) |
| `reg_ramp` | waga kary rośnie liniowo od 0 do `reg_w` przez tyle kroków |
| `pred_first` | długość fazy przed przebiegiem właściwym, w której uczy się sam predyktor, na nieruchomym enkoderze. Straty są w `pred_history` |
| `idm_kind` | jak kotwica akcji czyta kod: `pair` = mała sieć widzi oba kody (dotychczasowa), `delta` = mała sieć widzi tylko ich różnicę, `ridge` = bez sieci, najlepszy odczyt liniowy z różnicy liczony wzorem dla każdej paczki |
| `idm_noise` | tylko `ridge`: odchylenie szumu, przez który odczyt musi się przebić. Bez niego kotwicę zadowalałby dowolnie mały ślad agenta |
| `idm_span` | odległość w krokach między porównywanymi kodami; odgadnąć trzeba wszystkie akcje pomiędzy |
| `touch_w` | dotyk: z kodu i akcji powiedz, czy ściana zatrzyma agenta. Zatrzymania i zwykłe kroki ważą po połowie, bo tych pierwszych jest 3–4% |
| `prime_background` | tło świata, w którym odbywa się faza wstępna: `same`, `none`, `static`, `changing` |
| `context=2` | enkoder widzi klatkę bieżącą i poprzednią, więc kod może trzymać prędkości. Epizod z T klatek ma wtedy T − 1 kodów |
| `replay`, `replay_pool`, `replay_top` | część każdej paczki to niedawne epizody, które model źle przewidział: z najgorszych `replay_top` spośród ostatnich `replay_pool`, według największego błędu jednego kroku |
| `train_episodes` | skończony zbiór danych: tyle epizodów, używanych w kółko; 0 = każdy epizod nowy. Np. `--set train_episodes=1000` w dowolnym eksperymencie na modelu płaskim |

Seed runu (`--seeds`) losuje wagi początkowe i, dopóki powyższe pola na to pozwalają, całą resztę.
Epizody pomiarów końcowych zależą zawsze od seeda runu. Przy ustawionym `noise_seed` wracają do
niego także losowania samych pomiarów (cele i próbki planowania, sondy MLP), więc runy różniące się
tylko `data_seed` albo `noise_seed` są mierzone identycznie.

Faza wstępna ma własny optymalizator i własny przebieg tempa uczenia. Przebieg właściwy zaczyna
potem od nowa, ze świeżym optymalizatorem i zwykłą rozgrzewką, więc różni się od zwykłego runu
tylko punktem startu enkodera (i głowic kotwic). Predyktor w fazie wstępnej się nie uczy, a przy
`target=ema` sieć docelowa jest po niej wyrównywana do enkodera. Faza wstępna bierze epizody z
osobnego strumienia, więc przebieg właściwy dostaje te same epizody co run o tym samym seedzie bez
fazy wstępnej, a na GPU także te same kierunki SIGReg (kotwice poza `tdisc` niczego nie losują).
Takie dwa runy można porównywać parami, seed po seedzie. Kroki fazy wstępnej mają w `track` numery
ujemne (od −`prime_steps`), wiersz kroku 0 opisuje sieć po fazie wstępnej, a straty tej fazy są w
pliku JSON pod `prime_history` (z własną numeracją kroków, od 1 do `prime_steps`).

W kroku `anchor_start` kotwice dochodzą od razu z pełną wagą, a optymalizator startuje od nowa:
puste oszacowania momentów i zwykła rozgrzewka przez `warmup` kroków (domyślnie 300), na
cosinusowym spadku tempa całego runu. Kotwica trafia więc na to samo, na co trafia na początku
zwykłego runu, tylko z ustaloną siecią, a do tego kroku przebieg jest taki sam jak bez kotwicy.
Bez restartu Adam pamiętałby skalę gradientów sprzed dołączenia: głowica kotwicy robiłaby przez
kilkadziesiąt kroków kroki kilka razy większe niż reszta sieci, a przycinanie gradientu,
zdominowane przez kotwicę o dużej wadze, spowalniałoby pozostałe straty przez tysiące kroków.
Samo `anchor_start` bez żadnej kotwicy zostawia tylko restart i służy za kontrolę. Kotwice
wyłączone są nadal liczone i zapisywane w historii strat, ale nie wchodzą do straty: ich głowice
nie dostają gradientu i się nie zmieniają.

**Pomiary (`metrics.py`, `planning.py`).** Sondy są dopasowywane na jednych epizodach i oceniane
na innych.

| Metryka | Znaczenie |
|---|---|
| `total_std` | pierwiastek ze średniej wariancji wymiaru; ok. 0 oznacza pełny kolaps |
| `rankme`, `part_ratio` | efektywny rząd embeddingów (maksymalnie 64) |
| `sens/<składnik>` | jaka część wariancji embeddingu zależy od danego składnika obrazu (obiektu, `background`, `wall`): 0 = embedding go ignoruje, 1 = nie koduje nic innego |
| `lin_r2/<czynnik>`, `mlp_r2/<czynnik>` | R² sondy liniowej i MLP dla pozycji danego obiektu |
| `within_r2/<czynnik>` | R² sondy liniowej dla ruchu w obrębie epizodu: od embeddingów i od pozycji odjęta jest średnia epizodu |
| `rollout_r2/agent@k`, `copy_r2/agent@k` | pozycja agenta odczytana z embeddingu przewidzianego k kroków naprzód oraz to samo dla założenia „nic się nie rusza” |
| `rollout_skill/agent@k` | jaką część błędu „nic się nie rusza” usuwa predyktor: 1 = idealnie, 0 = nie lepiej niż kopiowanie, poniżej 0 = gorzej |
| `plan_success` | odsetek epizodów, w których planowanie CEM do obrazu-celu kończy bliżej niż 0,06 od celu |
| `plan_success_wall`, `plan_success_open`, `plan_wall_frac` | tylko w świecie ze ścianą: to samo osobno dla epizodów, w których ściana stoi na prostej drodze od startu do celu, i dla pozostałych, oraz udział tych pierwszych (ok. 14%) |
| `plan_agent_success` (i reszta `plan_agent_*`) | to samo planowanie z celem określonym tylko na agencie: koszt planera to odległość między pozycją agenta odczytaną sondą liniową z przewidzianego kodu i z kodu obrazu-celu, a nie odległość całych kodów. To diagnostyka, a nie metoda, bo sonda jest dopasowana do prawdziwych pozycji: pokazuje, ile model mógłby, gdyby reszta kodu nie liczyła się do celu |
| `plan_rank_encoded`, `plan_rank_predicted` | czy koszt planera ustawia plany w dobrej kolejności: korelacja rang między prawdziwym kosztem 32 losowych planów z jednego stanu a kosztem liczonym w kodzie (1 = ta sama kolejność, 0 = brak związku). `encoded` bierze kody prawdziwych klatek, więc mierzy samą odległość w kodzie; `predicted` bierze kody z predyktora, więc mierzy to, na czym planer naprawdę pracuje. Różnica obu to wina predyktora |
| `settled_at` | pierwszy krok, od którego udziały wszystkich składników trzymają się w granicach 0,1 od wartości końcowych: kiedy rozstrzygnęła się treść kodu (z dokładnością do `track_every`) |
| `wall_skill`, `wall_pass`, `free_pass`, `wall_blocked_frac` | tylko w świecie ze ścianą: czy predyktor wie, że ściana zatrzymuje agenta (opis niżej) |
| `part_sens/<kod>/<składnik>`, `part_lin_r2/<kod>/<czynnik>`, `part_std/<kod>`, `part_rankme/<kod>`, `part_static_frac/<kod>` | tylko przy `reg_mode=split`: te same miary policzone osobno w każdym z dwóch kodów (`batch` to pierwsza połowa wymiarów, `centered` druga) |
| `static_frac`, `static_frac_truth/<czynnik>` | udział wariancji leżący między epizodami oraz ta sama liczba policzona dla prawdziwej pozycji obiektu (punkt odniesienia) |
| `bg_explains_z` | R² sondy odwrotnej: kod tła → średni embedding epizodu (tylko tło statyczne) |
| `train_minutes`, `diverged` | czas uczenia; czy strata przestała być skończona |

Jak powstaje `sens`: świeże epizody są kodowane dwa razy, raz bez zmian i raz po podmianie jednego
składnika (np. tła) na ten z sąsiedniego epizodu, przy reszcie obrazu bez zmian. Miarą jest średni
kwadrat odległości między oboma embeddingami podzielony przez podwojoną wariancję całkowitą
(wskaźnik wrażliwości całkowitej w estymatorze Jansena). Nie wymaga dopasowania żadnej sondy.
Dla kodu, który jest sumą części zależnych od pojedynczych składników, wskaźniki sumują się do 1;
interakcje między składnikami podnoszą sumę powyżej 1.

Jak powstaje `wall_skill`: dla każdego kroku epizodów testowych predyktor dostaje prawdziwy kod
klatki i akcję, a sonda liniowa odczytuje współrzędną x agenta z kodu bieżącego i z przewidzianego.
Różnica obu odczytów to ruch, którego model się spodziewa. `free_pass` to jaka część ruchu
żądanego przez akcję pojawia się w tym oczekiwaniu na krokach, na których ściana nie zadziałała
(współczynnik regresji; 1, gdy predykcja i odczyt są dobre). `wall_pass` to ta sama liczba na
krokach, na których ściana agenta zatrzymała, czyli prawdziwy ruch w x był zerowy: 1 dla modelu,
który przechodzi przez ściany, 0 dla modelu, który każde zatrzymanie przewiduje.
`wall_skill` = 1 − `wall_pass` / `free_pass`. Gdy oczekiwany ruch w ogóle nie podąża za agentem
(`free_pass` poniżej 0,5, np. kod bez agenta), miara nie ma sensu i jest pusta. Ściana zatrzymuje
agenta w ok. 3% kroków (`wall_blocked_frac`). Miara nie zużywa liczb losowych.

Sufit planera w świecie ze ścianą: `uv run python -m jepalab.planning` puszcza to samo planowanie
z modelem idealnym (krok świata zamiast predyktora, pozycje zamiast kodu) i z takim samym modelem,
który nie zna ściany. Na 8192 epizodach (`--episodes 8192`, kilkanaście sekund na CPU) model
idealny ma `plan_success` 0,935, a nieznający ściany 0,906; w epizodach ze ścianą na drodze 0,556
i 0,354. Planer z horyzontem 6 kroków i epizod o 15
ruchach nie zawsze pozwalają obejść ścianę przez drzwi, więc znajomość ściany jest warta najwyżej
ok. 3 punktów `plan_success` i ok. 20 punktów `plan_success_wall`. Wynik powyżej 0,94 w pojedynczym
runie z 64 epizodami to szczęście losowania, a nie lepszy model.

O czym trzeba pamiętać przy czytaniu tabel:

- Sondy standaryzują cechy, a `rankme` i `sens` nie zależą od skali, więc reprezentacja o znikomej
  skali może nadal mieć wysokie R² i wysoki rząd. Dlatego wszystko trzeba czytać razem z `total_std`.
- `lin_r2` jest zdominowane przez to, gdzie obiekt jest w epizodzie jako całości, bo pozycje
  zmieniają się powoli. `within_r2` pyta, czy embedding śledzi sam ruch.
- `static_frac` słabo rozróżnia przypadki w tym świecie: nawet kod trzymający dokładnie pozycję
  kropki ma ok. 0,9 (`static_frac_truth/agent`), bo pozycja zmienia się powoli. Bezpośrednią miarą
  kodowania tła jest `sens/background`, a pomocniczą `bg_explains_z`.
- `rollout_r2` bez odniesienia myli: po jednym kroku samo „nic się nie rusza” daje R² bliskie 1.
  Dlatego w tabelach domyślnie jest `rollout_skill`.

## Eksperymenty

Wszystkie światy w eksperymentach 1–3 mają trzy kontrole: `ctrl_random` (enkoder nieuczony: dół),
`ctrl_supervised` (enkoder uczony regresją prawdziwych pozycji: góra) i `ctrl_autoenc`
(rekonstrukcja klatki). W kontrolach predyktor uczy się na gotowych embeddingach i ich nie
kształtuje.

Progi podane niżej to propozycje. Warto je zatwierdzić lub zmienić przed uruchomieniem, nie po.

### Eksperyment 1: kotwice kontra regularyzator (`exp1`, 26 warunków)

- **Pytanie:** czy sygnał z otoczenia decyduje, co zostaje w reprezentacji, a regularyzator tylko
  o tym, że coś zostaje?
- **Warunki:** `<świat>-<regularyzator>-<kotwica>`, gdzie świat to `clean` lub `static`
  (statyczne tło), regularyzator to `none` lub `sigreg`, a kotwica to `none`, `idm` (akcja z dwóch
  kolejnych embeddingów), `reward` lub `receptor` (regresja do wyjścia zamrożonej losowej sieci).
  Bez EMA i bez stop-gradientu. Dodatkowo `<świat>-ema` (klasyczna heurystyka jako punkt
  odniesienia) i `<świat>-posthoc` (enkoder uczony bez akcji i zamrożony, predyktor z akcją
  dotrenowany później, schemat V-JEPA 2-AC).
- **Oczekuję:**
  - `*-none-none`: pełny kolaps (`total_std` ok. 0);
  - `*-none-<kotwica>`: brak kolapsu, ale niski `rankme`;
  - `static-sigreg-none`: wysoki `rankme`, wysokie `sens/background`, niskie `sens/agent` i
    `lin_r2/agent`;
  - `static-sigreg-idm` i `static-sigreg-reward`: `lin_r2/agent` i `sens/agent` wysokie;
  - `static-posthoc`: niskie `plan_success`, przy `clean-posthoc` wysokie.
- **Obala:** `static-sigreg-none` zachowuje kropkę (`lin_r2/agent` ≥ 0,9) albo
  `static-sigreg-idm` jej nie zachowuje (`lin_r2/agent` < 0,8).
- W świecie `clean` jedynym składnikiem obrazu jest agent, więc `sens/agent` powinno wyjść ok. 1
  w każdym warunku bez kolapsu. To wbudowany test samej miary.

### Eksperyment 2: adaptacja (`exp2`, 27 warunków)

- **Pytanie:** czy regularyzator liczony na embeddingach wycentrowanych w obrębie trajektorii
  naprawia pułapkę statycznego tła bez kotwicy opartej na akcjach (IDM) i bez różnic pikseli?
  Predyktor dostaje akcję we wszystkich warunkach.
- **Warunki:** `<świat>-<metoda>`. Światy: `static` (statyczne tło), `moving` (ruchomy
  dystraktor), `walls` (statyczne ściany wpływające na ruch). Metody: `baseline` (SIGReg po batchu
  w każdym kroku, jak w LeWM), `time` (SIGReg po osi czasu), `flat` (wszystkie embeddingi razem),
  `centered` (testowany pomysł), `adapt` (to samo co `centered`, ale średnia po czasie jest odjęta
  także od samej reprezentacji, więc widzi ją również strata predykcji), `idm`, `tdisc` (temporal
  discrimination). W świecie `walls` tylko `baseline`, `centered`, `adapt`, `idm`.
- **Skala regularyzatora:** we wszystkich trybach SIGReg jest mnożony przez tę samą liczbę
  (liczbę epizodów w batchu), a nie przez liczbę próbek danego trybu. Jedna waga `reg_w` oznacza
  więc taki sam nacisk na to samo odstępstwo od rozkładu Gaussa, a tryby różnią się tylko tym,
  który zbiór próbek ma wyglądać gaussowsko.
- **Oczekuję:** w `static` wariant `centered` jest wyraźnie lepszy od `time` i bliski `idm`
  (`sens/background` niskie, `sens/agent` i `lin_r2/agent` wysokie); w `moving` nie pomaga
  (`sens/distractor` zostaje); `walls-adapt` gubi ściany (`sens/wall`, `lin_r2/wall`).
- **Obala:** brak przewagi `static-centered` nad `static-time` albo `lin_r2/agent` poniżej 0,8
  tam, gdzie `idm` ma ponad 0,9.
- Wariant `adapt` trzeba czytać inaczej. Jego kod z założenia nie zawiera niczego stałego w
  epizodzie, więc `lin_r2` (pozycja bezwzględna) i `lin_r2/wall` są w nim niskie z konstrukcji, a
  `bg_explains_z` nie jest liczone. Uczciwą miarą jest `within_r2/agent`, a rollout jest w nim
  oceniany względem pozycji liczonej od średniej epizodu. Nie ma też planowania, bo pojedynczej
  klatki nie da się zakodować bez reszty epizodu.

### Eksperyment 3: niepewność (`exp3`, 27 warunków)

- **Pytanie:** czy deterministyczny predyktor wypycha z reprezentacji czynnik losowy, ale ważny?
- **Warunki:** `<losowość>-<predyktor>[-reward]`. Obiekt `stoch` błądzi z krokiem 0,02 (`low`),
  0,06 (`mid`) lub 0,15 (`high`), a nagroda to minus odległość agenta od niego. Predyktor: `det`,
  `hetero` (średnia i wariancja na wymiar, strata NLL), `latent` (zmienna ukryta z członem KL).
  Sufiks `-reward` dodaje głowicę nagrody. Bez rolloutu i bez planowania.
- **Oczekuję:** w `det` wartości `lin_r2/stoch` i `sens/stoch` spadają wraz z losowością, w
  `hetero` i `latent` spadają wolniej.
- **Obala:** brak różnicy między predyktorami na wszystkich trzech poziomach losowości.

### Eksperyment 4: hierarchiczne przewidywanie reprezentacji (`exp4`, 20 warunków i 8 dodatkowych)

- **Pytanie:** czy o tym, co koduje poziom, decyduje jego horyzont predykcji, czy sama głębokość?
- **Model (`hier.py`):** jeden enkoder, głowice na poziomach 1–3. Każda głowica ma własny liniowy
  odczyt poziomu (64 wymiary na każdym poziomie, żeby poziomy były porównywalne), własny horyzont
  `k` i własny predyktor. Cel to kod z enkodera EMA ze stop-gradientem, standaryzowany na próbkę,
  a strata to Σ λ_i L_i.
- **Światy:** `ou` (trzy obiekty o czasach dekorelacji 3, 12 i 48 klatek, bez agenta),
  `ou_static` (to samo ze statycznym tłem), `agent` (dodatkowo sterowana kropka).
- **Warunki:** pełna nazwa to `<świat>-<nazwa>`, np. `ou_static-B_rev`. Pierwszych osiem wierszy
  tabeli istnieje w światach `ou` i `ou_static`.

| Nazwa | Głowice (poziom, horyzont) | Po co |
|---|---|---|
| `base_final` | (3,1) | zwykły JEPA: strata tylko na ostatnim poziomie |
| `A_k1` | (1,1) (2,1) (3,1) | wariant A: wszystkie poziomy, ten sam horyzont |
| `B` | (1,1) (2,5) (3,10) | wariant B: głębszy poziom, dalszy horyzont |
| `B_rev` | (1,10) (2,5) (3,1) | te same horyzonty przypisane odwrotnie |
| `final_multi` | (3,1) (3,5) (3,10) | trzy horyzonty z samego ostatniego poziomu |
| `B_ctx` | jak `B` | wariant D: najwyższy poziom widzi 4 klatki |
| `B_sigreg` | jak `B` | SIGReg na każdej głowicy zamiast EMA |
| `random` | jak `B` | sieć nieuczona: dół |
| `agent-B`, `agent-B_rev` | jak wyżej | wariant C bez akcji |
| `agent-B_act`, `agent-B_rev_act` | jak wyżej | wariant C: predyktor dostaje całą sekwencję akcji |

  Z `--extras` dochodzą `A_k5`, `B_rev_sigreg`, `base_final_sigreg` i `B_local` (bez gradientu
  między poziomami).
- **Jak czytać:** raport pokazuje każdą głowicę w osobnym wierszu `<warunek>:h<i>_L<poziom>_k<horyzont>`
  oraz surowe poziomy sieci w wierszach `<warunek>:raw_L<poziom>`. `copy_skill` to 1 minus stosunek
  błędu predykcji do błędu „kopiowania” (powyżej 0: predyktor jest lepszy niż założenie, że nic
  się nie zmienia). `future_r2/<czynnik>` to czynnik w chwili t+k odczytany z przewidzianego kodu,
  a `future_r2_copy` to to samo dla kodu z chwili t. `cka/*` porównuje kody głowic. `sens/*` i
  `within_r2/*` są liczone dla każdej głowicy tak samo jak w modelu płaskim. Powolny obiekt `ou2`
  prawie nie rusza się w obrębie 24 klatek, więc `lin_r2/ou2` mówi głównie, gdzie on jest w całym
  epizodzie, a `within_r2/ou2`, czy kod śledzi jego ruch.
- **Oczekuję:** `A_k1` daje niewielki zysk wobec `base_final` i nie zwiększa specjalizacji. W `B`
  głowica o horyzoncie `k` zachowuje czynniki przewidywalne po `k` krokach (dalekie horyzonty
  głównie wolny `ou2`), a w `B_rev` profil przenosi się razem z horyzontem. W `ou_static`
  wszystkie głowice, zwłaszcza dalekie, kodują głównie tło (`sens/background`). W `agent-*_act`
  specjalizacja według horyzontu słabnie dla sterowanej kropki.
- **Obala:** profile `lin_r2/ou0..ou2` na poziomach nie zmieniają się między `B` a `B_rev`. Wtedy
  specjalizacja wynika z głębokości, a nie z horyzontu.
- Surowych poziomów nie należy porównywać między sobą, bo mają różną szerokość. Porównuje się ten
  sam poziom między warunkami.

### Eksperyment 5: regularyzacja każdej warstwy (`exp5`, 3 warunki)

- **Pytanie:** czy presja przeciw kolapsowi ma działać tylko na wyjściu, czy na każdym etapie
  sieci?
- **Warunki:** ResNet-18 na CIFAR-10 w stylu LeJEPA (niezmienniczość na augmentacje i SIGReg):
  `final` (strata po ostatnim etapie), `per_block` (po każdym z czterech etapów), `blockwise` (po
  każdym etapie, bez gradientu między etapami).
- **Pomiary:** `acc/stage1..4` i `acc/concat` (klasyfikator liniowy: regresja grzbietowa do
  etykiet one-hot, tańszy zamiennik regresji logistycznej), `rankme/stage*`.
- Pierwsze uruchomienie pobiera CIFAR-10 (ok. 170 MB) do `data/`. Domyślnie 50 epok; więcej przez
  `--set epochs=100`.

### Eksperyment 6: wczesny wyścig (`exp6`, 8 warunków)

- **Punkt wyjścia:** w `exp2/moving-baseline` (agent i ruchomy dystraktor, SIGReg po batchu) kod
  trzyma albo agenta, albo dystraktor, nigdy oba. Na 12 seedach agent wygrał 8 razy, dystraktor 4
  razy (seedy 1, 3, 5, 11). O wyniku rozstrzyga pierwsze 200 kroków i później już się on nie
  zmienia.
- **Pytanie:** która część seeda rozstrzyga: wagi początkowe, kolejność epizodów treningowych czy
  losowe kierunki regularyzatora?
- **Warunki:** świat i konfiguracja jak w `exp2/moving-baseline`. Seed podany w `--seeds` losuje w
  każdym warunku wagi początkowe.

| Warunek | Epizody (`data_seed`) | Kierunki SIGReg (`noise_seed`) | Po co |
|---|---|---|---|
| `moving-repeat` | seed runu | dalszy ciąg strumienia wag | powtórka `exp2/moving-baseline`: czy ten sam seed daje dwa razy tego samego zwycięzcę |
| `moving-data0` | 0 | 0 | środek krzyża |
| `moving-data1…3` | 1, 2, 3 | 0 | zmienia się tylko kolejność epizodów |
| `moving-noise1…3` | 0 | 1, 2, 3 | zmieniają się tylko kierunki regularyzatora |

- **Zapis:** udziały `sens/agent` i `sens/distractor` co 10 kroków (`track`), straty uśredniane co
  50 kroków. Wiersz kroku 0 pokazuje, którego obiektu sieć „słucha” bardziej przed uczeniem.
- **Jak czytać:** `report exp6 --per-seed`. Zwycięzcą runu jest składnik, którego `sens` wychodzi
  ok. 1. Jeśli rozstrzygają wagi początkowe, dany seed ma tego samego zwycięzcę we wszystkich
  siedmiu warunkach krzyża, a stosunek udziałów w kroku 0 przewiduje wynik. Jeśli rozstrzyga
  kolejność epizodów, zwycięzca zmienia się w ramieniu `data`, a w ramieniu `noise` nie; dla
  kierunków odwrotnie.
- **Oczekuję**, bez dużej pewności, że rozstrzygają wagi początkowe: epizody i kierunki są
  losowane od nowa w każdym kroku, więc ich wpływ się uśrednia, a wagi działają przez cały wyścig.
- **Obala:** zwycięzca zmienia się w obrębie jednego seeda między warunkami krzyża na co najmniej
  dwóch z czterech seedów.
- Najpierw trzeba spojrzeć na `moving-repeat`. Przebiegi na karcie NVIDIA nie muszą być powtarzalne
  co do bitu (`cudnn.benchmark`), więc jeśli powtórka daje innego zwycięzcę niż `exp2` na tym samym
  seedzie, wynik nie jest funkcją seeda i krzyż można czytać tylko statystycznie, na większej
  liczbie seedów.

### Eksperyment 7: kiedy kotwica działa (`exp7`, 10 warunków)

- **Punkt wyjścia:** kotwica IDM z wagą 1 od pierwszego kroku nie zadziałała nigdzie, gdzie
  regularyzator znalazł sobie inną treść. W `exp1/static-sigreg-idm` (4 seedy) strata IDM przez
  całe uczenie stoi na 0,333, czyli na wartości, którą daje odpowiedź „zawsze zero”. W
  `exp2/moving-idm` schodzi tylko na seedach, na których agent i tak wygrał wyścig (0 i 2), a na
  seedach 1 i 3 stoi na 0,333.
- **Pytanie:** czy to kwestia momentu (kotwica nie zdąża, zanim kod się ustali), siły (waga 1 to
  za mało), czy kod raz ustalony jest dla kotwicy zamknięty?
- **Warunki:** `<świat>-<wariant>`, światy `static` (statyczne tło) i `moving` (dystraktor).

| Wariant | Co się dzieje | Co sprawdza |
|---|---|---|
| `idm-prime` | faza wstępna: 1000 kroków samej kotwicy (waga 1). Potem zwykły przebieg bez żadnej kotwicy | czy wystarczy samo pierwszeństwo: przebieg różni się od `baseline` tylko enkoderem, od którego startuje |
| `idm-first` | ta sama faza wstępna, a w przebiegu właściwym kotwica zostaje (waga 1) | pierwszeństwo razem z dalszą obecnością kotwicy, która już działa |
| `idm100` | bez fazy wstępnej, waga 100 od pierwszego kroku | siłę |
| `idm100-at1000` | do kroku 1000 zwykły przebieg bez kotwicy; w kroku 1000 kotwica dochodzi z wagą 100, a optymalizator startuje od nowa | czy silna kotwica odzyska czynnik, który już wypadł: ma te same warunki co na starcie `idm100`, tylko sieć jest już ustalona |
| `restart-at1000` | sam restart optymalizatora w kroku 1000, bez kotwicy | kontrola do `idm100-at1000`: co zmienia sam restart |

- **Odniesienie:** waga 1 od kroku 0 to `exp1/static-sigreg-idm` i `exp2/moving-idm` (po 4 seedy),
  a brak kotwicy to `exp2/static-baseline` (4 seedy) i `exp2/moving-baseline` (12 seedów).
  Porównanie jest parami po seedzie: każdy wariant startuje z tych samych wylosowanych wag enkodera
  i predyktora co run odniesienia o tym samym seedzie (faza wstępna zmienia potem enkoder), a w
  przebiegu właściwym dostaje te same epizody i (na GPU) te same kierunki SIGReg. W `moving`
  dystraktor wygrał bez kotwicy na seedach 1, 3, 5 i 11, więc to na nich widać, czy wariant odwraca
  wynik.
- **Zapis:** udziały składników co 50 kroków, straty uśredniane co 50 kroków. Kroki fazy wstępnej
  mają w `track` numery od −1000 do −50, a jej straty są w `prime_history`.
- **Jak czytać:** `sens/agent`, `lin_r2/agent`, `plan_success` oraz strata `idm` (0,333 = kotwica
  martwa).
  - *Warianty z fazą wstępną.* Najpierw `prime_history`: jeśli strata `idm` nie spadła tam
    wyraźnie poniżej 0,333, kotwica sama nie nauczyła się w 1000 kroków i oba warianty nic nie
    rozstrzygają (wtedy dłuższa faza:
    `--only '*-idm-prime' '*-idm-first' --set prime_steps=3000 --out results_prime3000`). Wiersz
    kroku 0 w `track` mówi, ile kodu zajmuje agent po fazie wstępnej, a dalsze wiersze, czy z niego
    wypada. W tym samym wierszu trzeba sprawdzić `total_std` i `rankme`: sama kotwica nie pilnuje
    skali ani rzędu kodu. Jeśli są daleko od wartości zwykłego runu (`total_std` ok. 1), pierwsze
    kroki przebiegu właściwego przestawiają cały kod i utrata agenta może wynikać z tego, a nie z
    braku efektu pierwszeństwa. W `idm-prime` strata `idm` w przebiegu właściwym jest liczona
    zamrożoną głowicą na zmieniającym się kodzie, więc jej wzrost nie znaczy jeszcze, że agent
    wypadł: o tym mówi `sens`.
  - *`idm100-at1000`.* Wiersze `track` do kroku 1000 pokazują, co było w kodzie, zanim doszła
    kotwica (to ten sam przebieg co `baseline`), a strata `idm` w historii po kroku 1000, czy
    głowica w ogóle ruszyła. Wynik porównuje się z `restart-at1000` o tym samym seedzie: różni je
    tylko kotwica.
  - *Świat `moving`.* Sukces wariantów z fazą wstępną na dwóch seedach to słaby dowód. Faza
    wstępna zmienia punkt startu, więc wyścig rozgrywa się od nowa, a bez kotwicy agent wygrywa 8
    razy na 12: dwa sukcesy z dwóch zdarzą się wtedy z prawdopodobieństwem 0,44. Porażka jest
    informacją, a sukces dopiero razem z przebiegiem `sens/agent` (agent trzyma kod od wiersza 0)
    albo na większej liczbie seedów. Mocniejszy test to `static`, gdzie bez kotwicy agent nie
    wygrał na żadnym z 4 seedów.
- **Oczekuję**, jeśli decyduje pierwszeństwo: `idm-prime` i `idm-first` kodują agenta w obu
  światach (`lin_r2/agent` ≥ 0,9; `sens/agent` mówi, jaką część kodu zajmuje), `idm100` też, a
  `idm100-at1000` nie. `restart-at1000` powinien wyjść jak `baseline`.
- **Obala:** hipotezę pierwszeństwa obala `idm-prime` bez agenta w kodzie, mimo że po fazie
  wstępnej agent w nim był. Hipotezę zamkniętego kodu obala `idm100-at1000` z agentem w kodzie,
  jeśli w `restart-at1000` go nie ma. Jeśli z wariantów z kotwicą działa tylko `idm100`, decyduje
  siła, a nie moment.

### Eksperyment 8: częściowa adaptacja (`exp8`, 6 warunków)

- **Punkt wyjścia:** SIGReg po batchu (`baseline`) trzyma to, co w epizodzie stałe (tło w
  `static`, ścianę w `walls`), i gubi agenta: planowanie 0–5%. SIGReg wewnątrz epizodu
  (`centered`) trzyma agenta i gubi wszystko, co stałe, także ścianę: planowanie 100% w `static`,
  ale 89–92% w `walls`, gdzie kontrola nadzorowana, która zna ścianę, ma 98%.
- **Pytanie:** czy mieszanina obu członów daje kod z agentem i ze ścianą, czy jedna strona nadal
  bierze cały kod?
- **Warunki:** `<świat>-mixed<p>` dla p = 10, 50, 90, światy `static` i `walls`. Regularyzator to
  (1 − p/100) · człon po batchu + (p/100) · człon wewnątrz epizodu. Końce skali już istnieją:
  `exp2/<świat>-baseline` (p = 0) i `exp2/<świat>-centered` (p = 100), po 4 seedy.
- **Jak czytać:** `sens/agent` obok `sens/wall` lub `sens/background`, `lin_r2/wall`,
  `plan_success`, a do tego `static_frac` i `total_std`. Oba człony da się spełnić naraz tylko
  wtedy, gdy część kodu stała w epizodzie niesie ok. 1/16 wariancji. W kodzie z `centered` niesie
  ona 70–76%, więc mieszanina nie jest neutralną interpolacją: naciska na kod, który w obrębie
  epizodu zmienia się szybciej.
- **Oczekuję:** agent w kodzie przy każdym p (członu wewnątrz epizodu nie da się spełnić niczym,
  co w epizodzie stoi). Czy treść stała zostaje obok niego, nie wiem: to jest właściwy wynik.
- **Obala** hipotezę „zwycięzca bierze wszystko”: `sens/agent` oraz `sens/wall` (albo
  `sens/background`) powyżej 0,1 w tym samym runie. W `walls` taki kod powinien też podnieść
  `plan_success` ponad wynik `centered`.

### Eksperyment 9: horyzont jako filtr (`exp9`, 12 warunków)

- **Punkt wyjścia:** w eksperymencie 4 głowica o horyzoncie 10 trzyma tylko najwolniejszy obiekt,
  a głowica o horyzoncie 1 dwa wolniejsze, niezależnie od poziomu, na którym siedzi (jeden seed).
  Najszybszy obiekt (czas dekorelacji 3 klatki) wypada z ostatniego poziomu już przy horyzoncie 1,
  chociaż jego pozycja po jednej klatce jest nadal skorelowana z obecną na poziomie 0,72.
- **Pytanie:** czy obiekt zostaje w kodzie według własnej przewidywalności na danym horyzoncie,
  czy według miejsca w kolejności obiektów (zostaje ten, kto jest najbardziej przewidywalny z
  obecnych)?
- **Warunki:** model z eksperymentu 4 z jedną głowicą na ostatnim poziomie (zwykły JEPA z celem
  EMA), jeden horyzont na run.
  - `full-k<k>`: cztery obiekty OU o czasach dekorelacji τ = 6, 12, 24 i 48 klatek, horyzont
    k = 1, 2, 3, 4, 6, 8, 12, 16, 20.
  - `noslow-k<k>`: ten sam świat bez najwolniejszego obiektu, k = 8, 12, 16.
- **Jak czytać:** `sens/ou<i>` każdego obiektu jako funkcja ilorazu k/τ. Horyzonty są dobrane tak,
  że ilorazy 1/6, 1/4, 1/3, 1/2 i 2/3 występują dla co najmniej trzech obiektów, więc krzywe
  obiektów da się nałożyć na siebie punkt w punkt.
- **Oczekuję**, jeśli decyduje własna przewidywalność: krzywe czterech obiektów pokrywają się na
  osi k/τ, a w `noslow` obiekt o τ = 24 wypada przy tym samym k co w `full`.
- **Obala** tę hipotezę na rzecz kolejności: krzywe się nie pokrywają (najwolniejszy obecny obiekt
  zostaje zawsze, pozostałe wypadają wcześniej, niż wynikałoby z ich k/τ), a w `noslow` obiekt o
  τ = 24 jest w kodzie przy horyzoncie, przy którym w `full` go nie było.
- Przy k = 20 z epizodu o 24 klatkach zostają tylko 4 pary (klatka, klatka o 20 późniejsza), więc
  gradient jest tam bardziej zaszumiony niż przy krótkich horyzontach.

### Eksperyment 10: kształt kary (`exp10`, 10 warunków)

- **Punkt wyjścia:** SIGReg żąda, żeby kod był izotropowym rozkładem Gaussa, czyli żeby zmieniało
  się wszystkie 64 wymiary, każdy niezależnie od pozostałych. Pozycja agenta to dwie liczby, a wzór
  tła 192. W `exp1` kod z SIGReg trzyma tło na 4 seedach z 4, a kotwica o wadze 1 (IDM albo nagroda)
  nic nie zmienia: strata IDM stoi na 0,333. Bez żadnej kary sama nagroda daje kod z agentem na 4
  seedach z 4 i planowanie 83–100%, przy skali kodu bliskiej zera (`total_std` 0,01–0,03).
- **Pytanie:** czy to żądanie treści, a nie samo przewidywanie, oddaje kod tłu i odbiera głos
  kotwicom? Jeśli tak, kara pilnująca wyłącznie skali powinna zostawić wybór treści kotwicom.
- **Warunki:** `<świat>-<kara>-<kotwica>`.
  - Kara `var`: sam próg na odchylenie standardowe każdego wymiaru (VICReg bez członu kowariancji,
    `reg_kind=vicreg cov_w=0`). Spełnia ją kod, który 64 razy powtarza jedną liczbę.
  - Kara `vicreg`: próg i człon kowariancji, który żąda 64 nieskorelowanych wymiarów, czyli znowu
    treści. To kontrola: różni się od `var` tylko żądaniem rzędu.
  - Świat `static` (statyczne tło): kotwice `none`, `idm`, `reward`, każda z wagą 1 od kroku 0.
  - Świat `moving` (dystraktor): `none` i `idm`.
- **Odniesienie:** te same warunki z SIGReg to `exp1/static-sigreg-none`, `-idm`, `-reward` (po 4
  seedy, wszędzie tło) oraz `exp2/moving-baseline` i `moving-idm` (seedy 0 i 2: agent, 1 i 3:
  dystraktor, z kotwicą tak samo jak bez niej).
- **Zapis:** udziały składników i straty co 50 kroków.
- **Jak czytać:** `report exp10 --per-seed`. Najpierw `total_std` i `rankme`: kara `var` nie pilnuje
  rzędu, więc kod może mieć kilka wymiarów i to nie jest awaria. Potem `sens/agent` i
  `lin_r2/agent`, strata kotwicy w `history` (IDM: 0,333 = kotwica martwa) i `plan_success`.
- **Oczekuję**, bez dużej pewności:
  - `static-var-none`: kod o niskim rzędzie z samym tłem (bez kotwicy nadal wygrywa to, co
    najłatwiej przewidzieć);
  - `static-var-idm`, `static-var-reward`: agent w kodzie (`lin_r2/agent` ≥ 0,9), strata kotwicy
    wyraźnie poniżej wartości trywialnej;
  - `static-vicreg-*`: jak przy SIGReg, czyli tło i martwe kotwice;
  - `moving-var-idm`: agent na obu seedach, także na seedzie 1.
- **Obala:** `static-var-idm` i `static-var-reward` z `lin_r2/agent` poniżej 0,5. Wtedy kotwica o
  wadze 1 przegrywa niezależnie od kształtu kary, przyczyną jest wyścig na starcie, a faza wstępna
  z `exp7` pozostaje konieczna. Jeśli kotwice działają także przy `vicreg`, winne jest coś
  swoistego dla SIGReg, a nie żądanie rzędu.
- **Zastrzeżenie o sile kontroli:** `var` i `vicreg` różnią się jednym członem, ale z domyślnymi
  wagami ten człon żąda rzędu dużo mocniej niż SIGReg. Kary policzone na ręcznie zbudowanych kodach
  (64 epizody, bez modelu, już z wagami): kod stały 1,58 / 1,58 / 2,57 (`var` / `vicreg` / SIGReg),
  64 kopie jednej liczby o odchyleniu 1: 0 / 50,4 / 1,1–1,3, 64 niezależne liczby o odchyleniu 1:
  0 / 0,80 / 0,06. Jeśli kotwice zadziałają przy `var` i padną przy `vicreg`, może to być skutek
  samej siły. Rozstrzyga to `vicreg` z `cov_w=0.2`, przy którym kopie kosztują 1,26, czyli tyle co
  w SIGReg (komenda w sekcji komend, wyniki w `results_cov02`).

### Eksperyment 11: ściana, czyli rzecz nieruchoma, ale ważna (`exp11`, 10 warunków)

- **Punkt wyjścia:** ściana stoi, więc kara liczona wewnątrz epizodu (`centered`) nie daje jej
  miejsca w kodzie: `sens/wall` 0,00 na 4 seedach, model prowadzi agenta w ścianę. Kara po batchu
  trzyma ścianę i gubi agenta, a mieszanina obu członów w jednym kodzie (`exp8`) dała w 12 runach
  zawsze jedno albo drugie. Ile to kosztuje w planowaniu, mówi „Sufit planera”: model idealny ma
  93,5%, a idealny poza tym, że nie zna ściany, 90,6%. `walls-centered` ma 89–92%, czyli tyle, co
  model nieznający ściany.
- **Pytanie:** jak wprowadzić do kodu rzecz nieruchomą, ale potrzebną, i nie wpuścić przy tym
  rzeczy nieruchomej i niepotrzebnej (tła)?
- **Warunki:** światy `walls` (agent i ściana) oraz `wallsbg` (to samo ze statycznym tłem).

| Warunek | Co się dzieje | Co sprawdza |
|---|---|---|
| `walls-centered` | kara wewnątrz epizodu, bez kotwic | odniesienie: warunek z `exp2` zmierzony nowymi miarami |
| `walls-ctrl_supervised` | enkoder uczony regresją prawdziwych pozycji agenta i ściany | góra: ile daje kod, w którym ściana na pewno jest |
| `walls-split` | dwa kody: połowa wymiarów z karą po batchu, połowa z karą wewnątrz epizodu | czy podział fizyczny daje to, czego nie dała mieszanina |
| `walls-value-door` | `centered` i głowica nagrody o wadze 1; nagroda to minus odległość agenta od drzwi | czy sygnał wartości, którego nie da się przewidzieć bez ściany, wprowadza ją do kodu |
| `walls-value-centre` | to samo z nagrodą za odległość od środka areny | kontrola: ta nagroda ściany nie potrzebuje |
| `walls-value-door-at1000` | głowica nagrody za drzwi dochodzi w kroku 1000, optymalizator startuje od nowa | czy sygnał wartości działa także na kod już ustalony (w `exp7` kotwica akcji w świecie z tłem nie zadziałała) |
| `wallsbg-centered`, `wallsbg-ctrl_supervised`, `wallsbg-split`, `wallsbg-value-door` | jak wyżej, w świecie ze ścianą i tłem | czy kod bierze ścianę, a tło zostawia |

- **Zapis:** udziały składników i straty co 50 kroków; planowanie na 1024 epizodach.
- **Jak czytać:**
  - `lin_r2/wall` mówi, czy ścianę da się odczytać z kodu, a `wall_skill`, czy predyktor z niej
    korzysta. `sens/wall` może zostać małe także wtedy, gdy ściana w kodzie jest: dopisana do kodu
    agenta jako stałe przesunięcie o małej amplitudzie niesie mało wariancji.
  - W planowaniu liczy się `plan_success_wall` (model nieznający ściany ok. 0,35, sufit ok. 0,56),
    a nie `plan_success`, w którym różnica wynosi najwyżej 3 punkty.
  - W `*-split`: `report exp11 --only '*-split' --metrics 'part_sens/*' 'part_lin_r2/*'` pokazuje,
    co trzyma każdy z dwóch kodów.
- **Oczekuję:**
  - `walls-split`: ściana w kodzie `batch`, agent w kodzie `centered`, `wall_skill` powyżej 0,5;
  - `walls-value-door`: `lin_r2/wall` ≥ 0,8 i `wall_skill` powyżej 0,5; `walls-value-centre`: jak
    `walls-centered`;
  - `walls-value-door-at1000`: nie wiem. Kara wewnątrz epizodu nie widzi niczego, co w epizodzie
    stoi, więc nic ścianie nie zagradza drogi; jeśli mimo to nie wejdzie, kod ustalony jest
    zamknięty także dla sygnału wartości;
  - `wallsbg-split`: kod `batch` bierze tło, a ściana przepada, bo podział nie wie, co jest ważne;
  - `wallsbg-value-door`: agent i ściana w kodzie, `sens/background` ok. 0.
- **Obala:** `walls-value-door` z `lin_r2/wall` poniżej 0,5 (sygnał wartości o wadze 1 nie
  wprowadza treści nieruchomej) albo `walls-value-centre` ze ścianą w kodzie (wtedy działa
  jakakolwiek dodatkowa głowica, a nie treść sygnału). `walls-split` z jednym tylko składnikiem w
  obu kodach obala tezę, że wystarczy podział fizyczny.
- `walls-ctrl_supervised` pokazuje też, ile `wall_skill` da się w ogóle osiągnąć: ściana zatrzymuje
  agenta tylko w ok. 3% kroków, więc predyktor ma mało przykładów.

### Eksperyment 12: ruchoma kamera (`exp12`, 6 warunków)

- **Punkt wyjścia:** we wszystkich dotychczasowych eksperymentach kamera jest przybita do areny.
  To, co stoi w świecie, stoi wtedy także na obrazie: kara po batchu trzyma tylko to (tło, ścianę),
  a kara wewnątrz epizodu nie trzyma z tego nic. Oko działa inaczej: porusza się, więc rzeczy
  nieruchome zmieniają położenie na siatkówce przy każdym własnym ruchu.
- **Pytanie:** czy przy kamerze podążającej za agentem zwykła metoda (`baseline`: SIGReg po
  batchu, akcja tylko jako wejście predyktora, żadnej kotwicy) sama trzyma pozycję agenta, a ściana
  wchodzi do kodu jako coś, co zmienia się wraz z własnym ruchem?
- **Warunki:** `<świat>-<metoda>`. Światy `staticego` (statyczne tło) i `wallsego` (ściana), oba z
  `egocentric=True`. Metody `baseline`, `centered` i `ctrl_supervised` (góra dla tego świata).
- **Odniesienie:** te same światy z nieruchomą kamerą to `exp2/static-*` i `exp2/walls-*` (po 4
  seedy): `static-baseline` tło i planowanie 3–5%, `walls-baseline` ściana i planowanie 0–5%,
  `walls-centered` agent bez ściany.
- **Jak czytać:** kropka agenta stoi w środku każdej klatki, więc jego pozycję widać tylko po tym,
  gdzie jest reszta: brzegi areny, tło, ściana. Podmiana agenta między epizodami przesuwa cały
  widok, więc `sens/agent` mierzy tu zależność kodu od miejsca, z którego się patrzy. Kod, który
  trzyma „tło widziane z tego miejsca”, ma wysokie i `sens/agent`, i `sens/background` (suma
  powyżej 1). O tym, czy pozycja agenta jest w kodzie w użytecznej postaci, mówią `lin_r2/agent` i
  `plan_success`; o ścianie `lin_r2/wall` i `wall_skill`.
- **Oczekuję:** `staticego-baseline` z `lin_r2/agent` ≥ 0,9 i planowaniem powyżej 80% (przy
  nieruchomej kamerze 3–5%); `wallsego-baseline` z agentem i ze ścianą (`lin_r2/wall` ≥ 0,5,
  `wall_skill` powyżej 0,3). Co zrobi `centered`, nie wiem: przy ruchomej kamerze tło też zmienia
  się w obrębie epizodu, więc adaptacja może przestać je odsiewać.
- **Obala:** `staticego-baseline` z `lin_r2/agent` poniżej 0,5 i planowaniem poniżej 20%. Wtedy
  sam ruchomy czujnik nie usuwa pułapki statycznego tła.
- Zastrzeżenie: przy tej kamerze własne położenie zmienia cały obraz, więc ma na starcie dużą
  przewagę nad wszystkim innym. To jest mechanizm, o który chodzi, ale wynik nie mówi nic o
  świecie, w którym własny ruch zmienia obraz słabo.

### Eksperyment 13: wszystkie pułapki naraz (`exp13`, 7 warunków)

- **Punkt wyjścia:** każdy składnik „przepisu” był dotąd sprawdzany osobno, w świecie z jedną
  pułapką: adaptacja na statycznym tle (`exp2`), faza wstępna z kotwicą akcji na tle i na
  dystraktorze (`exp7`), sygnał wartości na obiekcie losowym (`exp3`).
- **Pytanie:** czy składniki działają razem w świecie, który ma wszystkie pułapki naraz, i co
  usuwa każdy z nich?
- **Świat `traps`:** agent, statyczne tło (nieruchome i nieważne), dystraktor (ruchomy i nieważny)
  oraz ściana (nieruchoma, ale zatrzymuje agenta). Nagroda to minus odległość agenta od drzwi.
- **Warunki:** każdy kolejny dokłada jeden składnik, dwa ostatnie przed kontrolą odejmują po
  jednym z pełnego przepisu.

| Warunek | Kara | Kotwice | Faza wstępna |
|---|---|---|---|
| `traps-baseline` | po batchu | brak | brak |
| `traps-centered` | wewnątrz epizodu | brak | brak |
| `traps-centered-idm` | wewnątrz epizodu | akcja (IDM), waga 1 | 1000 kroków samych kotwic, potem kotwice zostają |
| `traps-recipe` | wewnątrz epizodu | akcja i wartość (nagroda za drzwi), wagi 1 | jak wyżej |
| `traps-recipe-noprime` | wewnątrz epizodu | akcja i wartość | brak: kotwice od kroku 0 |
| `traps-recipe-batch` | po batchu | akcja i wartość | 1000 kroków |
| `traps-ctrl_supervised` | brak (regresja prawdziwych pozycji) | brak | brak |

- **Zapis:** udziały składników i straty co 50 kroków, planowanie na 1024 epizodach. Kroki fazy
  wstępnej mają w `track` numery ujemne, a jej straty są w `prime_history`.
- **Jak czytać:** `report exp13 --per-seed`. Cztery udziały `sens/*` mówią, co zajmuje kod;
  `lin_r2/wall` i `wall_skill`, czy jest w nim ściana; `plan_success_wall`, czy planowanie z niej
  korzysta. `plan_agent_success` to planowanie z celem określonym na samym agencie: jeśli jest
  wyraźnie wyższe od `plan_success`, przeszkadza reszta kodu, a nie model ruchu. Kontrola
  nadzorowana trzyma z konstrukcji także dystraktor, więc jest górą dla obecności treści, a nie
  dla jej wyboru.
- **Oczekuję:**
  - `traps-baseline`: tło, planowanie kilka procent;
  - `traps-centered`: dystraktor (w `exp2/moving-centered` wygrał na 4 seedach z 4);
  - `traps-centered-idm`: agent bez ściany, `wall_skill` ok. 0, planowanie ok. 90%;
  - `traps-recipe`: agent i ściana, `sens/background` i `sens/distractor` ok. 0, `wall_skill`
    powyżej 0,5;
  - `traps-recipe-noprime` i `traps-recipe-batch`: nie wiem, i to jest ich sens. Pierwszy mówi, czy
    pierwszeństwo kotwic jest konieczne, gdy kara nie nagradza tła; drugi, czy adaptacja jest
    konieczna, gdy kotwice mają pierwszeństwo.
- **Obala** przepis: `traps-recipe` bez agenta w kodzie (`lin_r2/agent` poniżej 0,9) albo ze
  ścianą nie lepiej odczytywalną niż w `traps-centered-idm`.
- Jeśli `traps-recipe` zawiedzie na ścianie, przyczynę pokazuje prostszy `exp11`
  (`walls-value-door`, `wallsbg-value-door`).

### Eksperyment 14: wyścig przy zmienionych rozmiarach kropek (`exp14`, 2 warunki)

- **Punkt wyjścia:** w `exp2` i `exp6` kod zajmował dystraktor na tych seedach, na których
  nieuczona sieć reagowała na agenta słabiej niż w ok. dwóch trzecich tak mocno jak na dystraktor.
  Miarą jest stosunek udziałów `sens/agent` do `sens/distractor` w kroku 0: cztery najniższe
  wartości z dwunastu (0,48–0,65) to cztery wygrane dystraktora, a pozostałe (od 0,69 w górę) to
  wygrane agenta. To zależność między seedami, a nie dowód przyczyny.
- **Pytanie:** czy zmiana samej reakcji startowej, przez rozmiar kropek, przesuwa zwycięzcę?
- **Warunki:** świat i metoda jak w `exp2/moving-baseline`, zmienione tylko promienie kropek.
  Stosunki w tabeli są policzone na sieciach nieuczonych, bez żadnego uczenia.

| Warunek | Promień agenta | Promień dystraktora | Stosunek udziałów w kroku 0 na seedach 0–3 | Zwycięzca |
|---|---|---|---|---|
| `exp2/moving-baseline` (odniesienie) | 1,3 | 2,0 | 0,93 / 0,60 / 0,88 / 0,48 | agent, dystraktor, agent, dystraktor |
| `moving-agentbig` | 2,0 | 1,3 | 2,1 / 2,3 / 2,1 / 1,0 | do sprawdzenia |
| `moving-distractorbig` | 1,0 | 3,0 | 0,43 / 0,25 / 0,51 / 0,31 | do sprawdzenia |

- **Zapis:** jak w `exp6`: udziały co 10 kroków, straty co 50. Wiersz kroku 0 w `track` pokazuje
  stosunek danego runu (na innym zestawie epizodów niż w tabeli, więc liczby mogą się nieco
  różnić).
- **Jak czytać:** `report exp14 --per-seed`; zwycięzcą runu jest składnik, którego `sens` wychodzi
  ok. 1.
- **Oczekuję:** w `moving-agentbig` agent wygrywa na wszystkich czterech seedach (także na 1 i 3), a
  w `moving-distractorbig` dystraktor na wszystkich czterech (także na 0 i 2).
- **Obala:** agent wygrywa w `moving-distractorbig` albo dystraktor w `moving-agentbig` na co
  najmniej dwóch seedach z czterech. Wtedy stosunek reakcji startowych nie jest przyczyną wyniku.
- Zastrzeżenie: większa kropka zmienia nie tylko reakcję nieuczonej sieci, ale też to, jak łatwo
  ją potem śledzić. Eksperyment sprawdza regułę „decyduje stosunek w kroku 0”, a nie rozdziela
  tych dwóch dróg.

### Eksperyment 15: kto dostaje głos pierwszy (`exp15`, 5 warunków)

- **Punkt wyjścia:** o treści kodu decyduje pierwsze ok. 150 kroków. Przy SIGReg wygrywa to, na co
  nieuczona sieć reaguje najsilniej, a przy `var` agent wygrał na każdym seedzie (`exp10`).
- **Pytanie:** czy loterię usuwa kara, która pilnuje skali każdego wymiaru osobno, czy raczej
  danie predykcji czasu, zanim kara zacznie decydować?

| Warunek | Co zmienia |
|---|---|
| `moving-visreg` | VISReg zamiast SIGReg: też żąda rozkładu Gaussa, ale skalę liczy osobno |
| `moving-ramp` | SIGReg narasta od zera przez 500 kroków |
| `moving-predfirst` | predyktor przez 300 kroków uczy się używać akcji na nieruchomym enkoderze |
| `static-visreg-idm`, `static-visreg-reward` | świat z tłem: czy przy VISReg ożywa kotwica o wadze 1, martwa przy SIGReg |

- **Seedy:** `moving-*` na 1, 3, 5 i 11, bo na nich SIGReg wybrał dystraktor. `static-*` na 0–3.
- **Oczekuję:** `moving-visreg` z agentem na 4 seedach z 4 (65%), `moving-predfirst` na co najmniej 3
  (60%), `moving-ramp` nie wiem; `static-visreg-*` z agentem w kodzie (45%).
- **Obala:** `moving-visreg` przegrywa na co najmniej 2 seedach. Wtedy to nie osobna skala pomaga `var`.

### Eksperyment 16: kotwica, która nie może umrzeć (`exp16`, 6 warunków)

- **Punkt wyjścia:** kotwica akcji o wadze 1 nie zadziałała w świecie z tłem na 4 seedach z 4, a w
  `traps-recipe-noprime` na 2 z 4. Hipoteza: jej czytnik, mała sieć, uczy się ignorować kod,
  zanim jest w nim cokolwiek o agencie.
- **Warunki:** światy `static` i `traps`, bez fazy wstępnej, trzy czytniki: `ridge`, `delta` i
  `delta3` (`delta` na trzech krokach). Reszta jak w runach, w których kotwica umarła
  (`exp1/static-sigreg-idm`, `exp13/traps-recipe-noprime`).
- **Jak czytać:** oprócz `lin_r2/agent` koniecznie `sens/agent` i `plan_success`. Kotwicę da się
  zadowolić małym śladem agenta: R² jest wtedy wysokie, a planowanie nadal słabe.
- **Oczekuję:** `ridge` żywy na 4 seedach z 4 (75%), `delta` na co najmniej 3 (55%).
- **Obala:** `ridge` martwy na co najmniej 2 seedach. Wtedy przyczyną nie jest czytnik.

### Eksperyment 17: jak ściśle kamera musi trzymać się agenta (`exp17`, 4 warunki)

- **Punkt wyjścia:** kamera idealnie podążająca za agentem usuwa pułapkę tła bez kotwic (`exp12`).
- **Warunki:** świat z tłem, zwykła metoda; kamera powtarza 25%, 50% albo 75% ruchu agenta
  (`gain25`, `gain50`, `gain75`) albo błądzi sama (`wander`). Końce skali już są:
  `exp1/static-sigreg-none` (kamera nieruchoma) i `exp12/staticego-baseline` (100%).
- **Reakcja nieuczonej sieci** (bez uczenia, seedy 0–3): udział agenta 0,85–0,93 już przy 25%, a przy
  `wander` tylko 0,04–0,09, za to udział kamery ok. 1.
- **Oczekuję:** agent w kodzie już przy 25–50% (60%); przy `wander` kod trzyma położenie kamery, a
  nie agenta (75%).
- **Obala** znaczenie własnego działania: `wander` z agentem w kodzie (`lin_r2/agent` ≥ 0,9).

### Eksperyment 18: dwie klatki naraz (`exp18`, 4 warunki)

- **Punkt wyjścia:** przy `var` i `vicreg` JEPA sama wybiera agenta. Z jednej klatki nie widać
  jednak, dokąd leci dystraktor, więc może agent wygrywa tylko dlatego, że rywala nie da się
  przewidzieć.
- **Warunki:** świat z dystraktorem, enkoder widzi dwie klatki: `sigreg`, `var`, `vicreg` oraz
  `var-idm` (z kotwicą akcji). Epizod ma 17 klatek, żeby kodów było nadal 16.
- **Oczekuję:** dystraktor wygrywa na większości seedów także przy `var` i `vicreg` (60%), a
  `var-idm` ratuje agenta (65%).
- **Obala:** agent nadal wygrywa przy `var` i `vicreg` na 4 seedach z 4. Wtedy preferencja jest
  prawdziwa i wniosek z `exp10` staje się dużo mocniejszy.
- Zastrzeżenie: sieć z dwiema klatkami na wejściu ma inne wagi początkowe, więc seedów nie da się
  porównywać parami z `exp10`. Przy `sigreg` stosunek reakcji startowych na seedach 0–3 wynosi
  0,66–0,76, czyli leży na progu z `exp14`. Ten warunek może się więc zmienić z powodu samego
  startu, a rozstrzygają `var` i `vicreg`.

### Eksperyment 21: od obecności do użycia (`exp21`, 5 warunków)

- **Punkt wyjścia:** ściana w kodzie nie znaczy, że predyktor o niej wie. Zatrzymuje agenta w 3–4%
  kroków, a w `exp11` wprowadziła ją nagroda, która prawie wprost podaje położenie drzwi.
- **Warunki:** świat ze ścianą, kara wewnątrz epizodu. Odniesienie: `exp11/walls-centered` i
  `exp11/walls-value-door`.

| Warunek | Co dostaje model |
|---|---|
| `walls-touch` | dotyk zamiast nagrody |
| `walls-replay` | żadnego sygnału z zewnątrz; połowa paczki to epizody z największym błędem |
| `walls-touch-replay` | oba |
| `walls-value-replay` | nagrodę z `exp11` i powtórki |
| `walls-value-sparse` | nagrodę tylko do 0,2 od drzwi (ok. 17% klatek) |

- **Oczekuję:** `touch` daje ścianę w kodzie, R² co najmniej 0,9 (70%); `value-replay` podnosi `wall_skill`
  ponad 0,62 na co najmniej 3 seedach z 4 (50%); `value-sparse` wprowadza ścianę słabiej niż nagroda gęsta (60%).
- **Obala:** `touch` bez ściany w kodzie; powtórki bez różnicy w `wall_skill` wobec `exp11`.

### Eksperyment 23: ćwiczenie przed doświadczeniem (`exp23`, 2 warunki)

- **Punkt wyjścia:** 1000 kroków samej kotwicy akcji wystarcza, żeby agent został w kodzie na stałe,
  także po jej wyłączeniu (`exp7/static-idm-prime`, 4 na 4). Ćwiczenie odbywało się jednak w tym
  samym świecie, w którym model potem żył.
- **Pytanie:** czy można ćwiczyć w świecie wymyślonym, jak mózg przed otwarciem oczu?
- **Warunki:** faza wstępna w świecie bez tła (`static-prime-empty`) albo z losowymi wzorami,
  nowymi w każdej klatce (`static-prime-patterns`); potem zwykłe uczenie w świecie ze stałym tłem,
  bez kotwicy.
- **Oczekuję:** `empty` nie wystarcza, bo enkoder nigdy nie widział tła (55%); `patterns` wystarcza (65%).
- **Obala:** `patterns` z agentem w kodzie na najwyżej 1 seedzie z 4.

## Opcje

```bash
uv run python -m jepalab.run <eksperyment> [opcje]   # exp1..exp18, exp21, exp23
```

| Opcja | Działanie |
|---|---|
| `--list` | wypisz warunki i zakończ |
| `--smoke` | kilka kroków na warunek, wyniki w `results/_smoke/` |
| `--seeds 0 1 2` | seedy (domyślnie 0 1 2) |
| `--only 'static-*'` | tylko warunki pasujące do wzorca |
| `--skip '*-ctrl_*'` | bez warunków pasujących do wzorca |
| `--extras` | także warunki dodatkowe |
| `--steps N` | liczba kroków uczenia (domyślnie 6000); rozgrzewka skraca się razem z nią, do najwyżej 10% kroków. `prime_steps` i `anchor_start` zostają bez zmian: przy krótszych runach exp7 trzeba je podać przez `--set` (`anchor_start` musi być mniejsze niż liczba kroków) |
| `--set klucz=wartość …` | nadpisz pola konfiguracji wszystkich wybranych warunków, np. `--set reg_w=0.05 world.bg_strength=0.3`; seedy i liczbę kroków ustawia się przez `--seeds` i `--steps` |
| `--device` | wybór urządzenia |
| `--amp` | obniżona precyzja dla szybkości (patrz „Urządzenie”) |
| `--force` | uruchom ponownie mimo istniejącego wyniku; zastępuje też wynik o innej konfiguracji |
| `--quiet` | bez linii postępu w terminalu (w logach zostają) |
| `--out KATALOG` | inny katalog wyników |

```bash
uv run python -m jepalab.report exp1                               # domyślne metryki
uv run python -m jepalab.report exp1 --smoke                       # wyniki testu dymnego
uv run python -m jepalab.report exp1 --names                       # jakie metryki istnieją
uv run python -m jepalab.report exp4 --metrics 'future_r2/*' copy_skill
uv run python -m jepalab.report exp4 --only 'ou-B*' --csv exp4.csv
uv run python -m jepalab.report exp2 --per-seed --only 'moving-*'  # każdy run w osobnym wierszu
```

Raport czyta wyniki z katalogu podanego w `--out` (domyślnie `results/`) i zapisuje tam
`report.md` oraz `report.csv`; `--no-save` to wyłącza. Średnia po seedach nie opisuje żadnego z
nich, gdy seedy kończą w różnych miejscach (jak w świecie `moving`, gdzie kod trzyma albo agenta,
albo dystraktor). Wtedy `--per-seed` pokazuje każdy run w wierszu `<wiersz> [seed k]` i zapisuje
tabelę jako `report_seeds.md` i `report_seeds.csv`.

Wynik zapisany, zanim konfiguracja dostała nowe pole, liczy się jako zrobiony z neutralną wartością
tego pola (`compat.py`). Dzięki temu runy eksperymentów 1–3 sprzed dodania fazy wstępnej i osobnych
seedów są nadal pomijane jako gotowe, a raport nie ostrzega o mieszaniu konfiguracji.

`--set` i `--steps` działają na wszystkie wybrane warunki, także na pola, które je od siebie
odróżniają, więc zwykle łączy się je z `--only`. Wyniki z nadpisaną konfiguracją trafiłyby do tego
samego katalogu co domyślne, dlatego trzeba wtedy podać osobne `--out`: bez niego runy, na których
miejscu leży już wynik o innej konfiguracji, nie wystartują. Opcje przyjmujące listę (`--seeds`,
`--only`, `--skip`, `--set`, a w raporcie `--metrics` i `--only`) można podać kilka razy; ich
wartości się sumują.

## Koszt

Eksperymenty 1–4 to 100 warunków, czyli 300 runów przy trzech seedach, a eksperyment 5 to 9
dłuższych runów. Zmierzone na karcie RTX 4070 Ti SUPER, razem z pomiarami końcowymi: run modelu
płaskiego (eksperymenty 1–3) ok. 4 min, hierarchicznego (eksperyment 4) ok. 5,5 min, CIFAR
(eksperyment 5) ok. 20 min. Czas każdego runu jest w `run.log` i w metryce `train_minutes`.

| Eksperyment | Runy w polecanym wariancie | Szacowany czas |
|---|---|---|
| 6 | 32 (8 warunków × seedy 0–3) | ok. 2 h 15 min (gęsty zapis dodaje ok. 10%) |
| 7 | 20 w wersji krótkiej, 40 w pełnej | ok. 1 h 25 min albo ok. 2 h 50 min (faza wstępna wydłuża cztery z dziesięciu warunków o ok. 10%) |
| 8 | 12 (6 warunków × seedy 0 i 1) | ok. 50 min |
| 9 | 12 (jeden seed) | ok. 70 min |
| 10 | 20 (10 warunków × seedy 0 i 1) | ok. 1 h 20 min |
| 11 | 20 (10 warunków × seedy 0 i 1) | ok. 1 h 25 min |
| 12 | 12 (6 warunków × seedy 0 i 1) | ok. 50 min |
| 13 | 14 (7 warunków × seedy 0 i 1) | ok. 1 h (trzy warunki mają fazę wstępną) |
| 14 | 8 (2 warunki × seedy 0–3) | ok. 40 min (gęsty zapis) |
| 15 | 20 | ok. 1 h 30 min (gęsty zapis) |
| 16 | 24 (6 warunków × seedy 0–3) | ok. 1 h 40 min |
| 17 | 16 (4 warunki × seedy 0–3) | ok. 1 h 10 min |
| 18 | 16 (4 warunki × seedy 0–3) | ok. 1 h 15 min (gęsty zapis) |
| 21 | 20 (5 warunków × seedy 0–3) | ok. 1 h 25 min |
| 23 | 8 (2 warunki × seedy 0–3) | ok. 35 min |

Czasy eksperymentów 15–23 są szacunkiem z mediany dotychczasowych runów (3,7–4,6 min zależnie od
gęstości zapisu). Powtórki i drugi rodzaj oceny planera nie były mierzone na tej karcie.

Czasy eksperymentów 10–14 są szacunkiem z pomiarów eksperymentów 2, 6 i 7 (run płaski 3,9 min, z
fazą wstępną 4,4 min, z zapisem co 10 kroków 4,6 min), a nie pomiarem. Eksperymenty 11–13 planują
na 1024 epizodach zamiast 64 i robią to dwa razy (drugi raz z celem określonym na samym agencie),
co powinno dodać kilkanaście sekund na run.

## Zastrzeżenia

- Kod eksperymentów 15–23 przeszedł tylko test dymny (po kilka kroków na warunek, na GPU Apple).
  Runów pełnej długości jeszcze nie było, a na CUDA nie był uruchamiany wcale, dlatego najpierw
  `--smoke`. Wcześniejsze eksperymenty przebiegają tak jak przed tą zmianą: w teście dymnym
  eksperymentów 1–3, 6–8, 10–14 oraz części 4 i 9 kod sprzed zmiany i po niej daje na GPU Apple
  identyczne liczby we wszystkim, co zapisywał stary kod (146 runów), a wszystkie 371 zapisanych
  wyników jest nadal rozpoznawanych jako gotowe. Runom płaskim dochodzą miary `plan_rank_*` i
  `settled_at` oraz zapis wag.
- Opisy „Oczekuję” przy eksperymentach 1–9 powstały przed ich uruchomieniem i nie były potem
  zmieniane. Część z nich się nie potwierdziła; aktualny stan wiedzy jest w punktach „Punkt
  wyjścia” przy eksperymentach 6–14.
- W opisach eksperymentów 2 i 8 planowanie w świecie `walls` jest porównane z wynikiem kontroli
  nadzorowanej, 98%. To jeden run na 64 epizodach. Sufit planera policzony na 8192 epizodach to
  93,5%, a model nieznający ściany ma 90,6% (patrz „Sufit planera”), więc brak ściany w kodzie
  kosztuje ok. 3 punkty, a nie 6–9.
- Przebiegi na karcie NVIDIA nie muszą być powtarzalne co do bitu (`cudnn.benchmark`), więc ten sam
  seed i ta sama konfiguracja mogą dać liczby różniące się na dalszych miejscach po przecinku. Na
  GPU Apple dwa przebiegi testu dymnego dały liczby identyczne.
- Hiperparametry (wagi strat, liczba kroków, szerokości sieci) nie były strojone. Uczciwe
  porównanie wymaga takiego samego budżetu strojenia dla każdej metody. Dotyczy to zwłaszcza wagi
  regularyzatora `reg_w` w eksperymencie 2: wspólna skala trybów SIGReg usuwa jedną oczywistą
  nierówność, ale nie zastępuje przeszukania `reg_w` osobno dla każdego trybu.
- Wyników z różnych urządzeń lub precyzji nie należy uśredniać razem bez sprawdzenia, czy się
  zgadzają.
- SIGReg jest napisany od zera na podstawie definicji z pracy LeJEPA. Stałe (17 węzłów, t od 0 do
  3, 256 kierunków) pochodzą z minimalnego przykładu autorów, którego repozytorium ma licencję
  CC BY-NC 4.0 (tylko użytek niekomercyjny).
- Wariant D w eksperymencie 4 podaje najwyższemu poziomowi 4 sklejone klatki. Nie ma tu sieci
  rekurencyjnej.
- Planowanie w świecie `walls` jest trudniejsze dla każdej metody, bo cel może leżeć za ścianą, a
  koszt to odległość w przestrzeni ukrytej.

## Układ kodu

| Plik | Zawartość |
|---|---|
| `jepalab/device.py` | wybór urządzenia, ziarna, generator liczb losowych na urządzeniu |
| `jepalab/world.py` | DotWorld |
| `jepalab/models.py` | enkoder, dekoder (kontrola), predyktor, „receptor” |
| `jepalab/losses.py` | SIGReg, VICReg, VISReg, tryby regularyzatora, NLL, temporal discrimination, kotwica liczona wzorem |
| `jepalab/metrics.py` | sondy, rząd, wrażliwość na składniki obrazu, udział statyczny, CKA |
| `jepalab/planning.py` | CEM w przestrzeni ukrytej, ocena w prawdziwym świecie i sufit planera przy idealnym modelu |
| `jepalab/replay.py` | skończony zbiór epizodów i powtarzanie źle przewidzianych |
| `jepalab/train.py` | pętla uczenia |
| `jepalab/flat.py` | model wszystkich eksperymentów poza 4, 5 i 9 oraz kontrole; wczytywanie zapisanych wag |
| `jepalab/hier.py` | model eksperymentu 4 |
| `jepalab/cifar.py` | eksperyment 5 |
| `jepalab/experiments.py` | rejestr warunków |
| `jepalab/run.py`, `jepalab/report.py` | uruchamianie, logi i tabele |
| `jepalab/compat.py` | neutralne wartości pól konfiguracji dodanych po powstaniu starszych wyników |
| `jepalab/overrides.py` | nadpisywanie pól konfiguracji z linii poleceń (`--set`) |
| `jepalab/play.py` | podgląd świata i ręczne sterowanie agentem |
