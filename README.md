# jepalab

Stanowisko do eksperymentów z kolapsem reprezentacji w JEPA: syntetyczny świat ze znanymi
czynnikami, mały model świata i pięć eksperymentów.

**Stan:** kod jest napisany i sprawdzony statycznie (składnia, linter, kontroler typów, dwa
niezależne przeglądy kodu). Żaden eksperyment nie był jeszcze uruchomiony, więc pierwszym krokiem
powinien być test dymny (`--smoke`). Hiperparametry są wartościami startowymi z literatury i nie
były strojone.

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
| 1–9, 0, Tab | światy eksperymentów: `exp1/clean`, `exp1/static`, `exp2/moving`, `exp2/walls`, `exp3/low`, `exp3/mid`, `exp3/high`, `exp4/ou`, `exp4/ou_static`, `exp4/agent`; Tab przechodzi do następnego |
| B | tło: brak, statyczne, zmienne |
| M, X, L, O | włącz lub wyłącz: ruchomy dystraktor, obiekt losowy, ścianę, obiekty OU |
| G | nagroda: odległość od środka albo od obiektu losowego |
| V | zakres jasności: od 0 do 1 albo od −1 do 2 (tło wychodzi poza zakres 0–1) |
| P | zrzut okna do `results/play/` |
| H, Esc | ukryj pomoc; wyjdź |

Opcje: `--world NAZWA` (pełna nazwa albo sama końcówka, np. `walls`), `--set klucz=wartość …`
(pola świata, np. `bg_strength`, `stoch_sigma`, `door_half`, `size`; dotyczy świata startowego),
`--episode N` (długość epizodu w klatkach, domyślnie 400; `0` zostawia długość z eksperymentu, czyli
16 lub 24 klatki), `--rate` (kroki świata na sekundę, domyślnie 8), `--panel` (bok panelu w
pikselach), `--seed`.

Wszystko poza agentem (dystraktor, obiekt losowy, obiekty OU, tło) idzie po trajektorii wylosowanej
na początku epizodu przez ten sam kod, który tworzy dane treningowe. W światach `exp4/ou` i
`exp4/ou_static` nie ma agenta, więc można tylko patrzeć. Podgląd wymaga ekranu i biblioteki
pygame, której same eksperymenty nie używają, stąd `--group play`.

## Komendy do uruchomienia eksperymentów

Wszystkie polecenia uruchamia się z katalogu projektu, po jednorazowym `uv sync`. Każde polecenie
`run` można przerwać i puścić ponownie: gotowe runy są pomijane. Gotowy run jest pomijany tylko
wtedy, gdy powstał z tą samą konfiguracją. Jeśli w katalogu leży wynik o innej konfiguracji (inne
`--steps` lub `--set`, albo zmienione od tamtej pory wartości domyślne), run nie jest ani pomijany,
ani nadpisywany: siatka zgłasza to na początku i na końcu, a decyzję podejmuje się przez `--force`
(zastąp) albo `--out` (osobny katalog).

### Test dymny wszystkiego

```bash
for e in exp1 exp2 exp3 exp4 exp5; do uv run python -m jepalab.run $e --smoke; done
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
| `results/<exp>/run.log` | wszystko, co wypisała siatka, z datą i godziną, dopisywane przy każdym uruchomieniu: polecenie, urządzenie, wersje, postęp każdego runu (strata i jej składniki co 200 kroków, efektywny rząd co 500 kroków), jednolinijkowy wynik runu, błędy i ostrzeżenia Pythona |
| `results/<exp>/<warunek>/seed<k>.json` | pełny wynik runu: konfiguracja, metryki, historia strat, przebieg efektywnego rzędu, czas uczenia, urządzenie, polecenie, wersje, czas startu i końca |
| `results/<exp>/<warunek>/seed<k>.log` | linie tego jednego runu; zostają także wtedy, gdy run zostanie przerwany w połowie |
| `results/<exp>/<warunek>/seed<k>.error.txt` | traceback, jeśli run rzucił wyjątek (pozostałe runy lecą dalej) |
| `results/<exp>/<warunek>/seed<k>.json.stale` | starszy wynik odsunięty na bok, gdy ponowny run (`--force`) się nie powiódł; raport go nie czyta |
| `results/<exp>/report.md`, `report.csv` | ostatnio wydrukowana tabela oraz komplet metryk wszystkich wierszy (średnia, CI, liczba seedów); zapisuje je każde wywołanie `jepalab.report` |
| `results/_smoke/…` | to samo dla testów dymnych |
| `results/play/*.png` | zrzuty okna z podglądu (klawisz P) |

Pliki są zapisywane i opróżniane z bufora po każdej linii, a plik JSON powstaje w całości albo
wcale. Dwie rzeczy nie są zapisywane: wagi modeli oraz częściowy stan runu. Run przerwany w
połowie zostawia tylko swój log i przy wznowieniu liczy się od początku.

`--quiet` ukrywa linie postępu w terminalu, ale w plikach zostają.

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
| `ou0…` | czerwony, zielony, niebieski | procesy OU o czasach dekorelacji `ou_taus` | `ou_taus` |
| `wall` | pionowa ściana z drzwiami | stała w epizodzie, blokuje agenta | `walls` |
| tło | szum 8×8 rozciągnięty na klatkę | `static`: jeden wzór na epizod; `changing`: nowy co klatkę | `background` |

**Model (`models.py`, `flat.py`).** Enkoder CNN (ok. 1,4 mln parametrów, GroupNorm zamiast
BatchNorm, żeby statystyki batcha same nie przeciwdziałały kolapsowi) daje 64-wymiarowy embedding
klatki. Predyktor MLP przewiduje embedding następnej klatki z bieżącego i z akcji. Strata to
predykcja o krok, rollout od pierwszej klatki, regularyzator i opcjonalne kotwice.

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
| `static_frac`, `static_frac_truth/<czynnik>` | udział wariancji leżący między epizodami oraz ta sama liczba policzona dla prawdziwej pozycji obiektu (punkt odniesienia) |
| `bg_explains_z` | R² sondy odwrotnej: kod tła → średni embedding epizodu (tylko tło statyczne) |
| `train_minutes`, `diverged` | czas uczenia; czy strata przestała być skończona |

Jak powstaje `sens`: świeże epizody są kodowane dwa razy, raz bez zmian i raz po podmianie jednego
składnika (np. tła) na ten z sąsiedniego epizodu, przy reszcie obrazu bez zmian. Miarą jest średni
kwadrat odległości między oboma embeddingami podzielony przez podwojoną wariancję całkowitą
(wskaźnik wrażliwości całkowitej w estymatorze Jansena). Nie wymaga dopasowania żadnej sondy.
Dla kodu, który jest sumą części zależnych od pojedynczych składników, wskaźniki sumują się do 1;
interakcje między składnikami podnoszą sumę powyżej 1.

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

## Opcje

```bash
uv run python -m jepalab.run <exp1..exp5> [opcje]
```

| Opcja | Działanie |
|---|---|
| `--list` | wypisz warunki i zakończ |
| `--smoke` | kilka kroków na warunek, wyniki w `results/_smoke/` |
| `--seeds 0 1 2` | seedy (domyślnie 0 1 2) |
| `--only 'static-*'` | tylko warunki pasujące do wzorca |
| `--skip '*-ctrl_*'` | bez warunków pasujących do wzorca |
| `--extras` | także warunki dodatkowe |
| `--steps N` | liczba kroków uczenia (domyślnie 6000); rozgrzewka skraca się razem z nią, do najwyżej 10% kroków |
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
```

Raport czyta wyniki z katalogu podanego w `--out` (domyślnie `results/`) i zapisuje tam
`report.md` oraz `report.csv`; `--no-save` to wyłącza.

`--set` i `--steps` działają na wszystkie wybrane warunki, także na pola, które je od siebie
odróżniają, więc zwykle łączy się je z `--only`. Wyniki z nadpisaną konfiguracją trafiłyby do tego
samego katalogu co domyślne, dlatego trzeba wtedy podać osobne `--out`: bez niego runy, na których
miejscu leży już wynik o innej konfiguracji, nie wystartują. Opcje przyjmujące listę (`--seeds`,
`--only`, `--skip`, `--set`, a w raporcie `--metrics` i `--only`) można podać kilka razy; ich
wartości się sumują.

## Koszt

Eksperymenty 1–4 to 100 warunków, czyli 300 runów przy trzech seedach, a eksperyment 5 to 9
dłuższych runów. Czas jednego runu nie jest zmierzony. Rozsądna kolejność: `--smoke`, potem jeden
seed eksperymentu 1 (26 runów), i dopiero po zmierzeniu czasu decyzja o reszcie. Czas każdego runu
jest w `run.log` i w metryce `train_minutes`.

## Zastrzeżenia

- Żaden eksperyment nie był jeszcze uruchomiony. Mimo dwóch przeglądów i kontroli statycznej
  pierwszy run może ujawnić błędy, dlatego najpierw `--smoke`.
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
| `jepalab/losses.py` | SIGReg, VICReg, tryby regularyzatora, NLL, temporal discrimination |
| `jepalab/metrics.py` | sondy, rząd, wrażliwość na składniki obrazu, udział statyczny, CKA |
| `jepalab/planning.py` | CEM w przestrzeni ukrytej i ocena w prawdziwym świecie |
| `jepalab/train.py` | pętla uczenia |
| `jepalab/flat.py` | model eksperymentów 1–3 i kontrole |
| `jepalab/hier.py` | model eksperymentu 4 |
| `jepalab/cifar.py` | eksperyment 5 |
| `jepalab/experiments.py` | rejestr warunków |
| `jepalab/run.py`, `jepalab/report.py` | uruchamianie, logi i tabele |
| `jepalab/overrides.py` | nadpisywanie pól konfiguracji z linii poleceń (`--set`) |
| `jepalab/play.py` | podgląd świata i ręczne sterowanie agentem |
