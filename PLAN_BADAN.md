# Plan badań: czego brakuje JEPA i jak to sprawdzić

Stan na 23 grudnia 2026. Podstawa: 371 runów pełnej długości (exp1–exp14), literatura wymieniona na końcu i trzy obliczenia bez uczenia sieci wykonane na potrzeby tego planu. Eksperymenty exp15–exp18, exp21 i exp23 są już w kodzie (komendy i opisy w `README.md`), ale nie były jeszcze uruchamiane. Pozostałe są propozycjami i czekają na wyniki tych pierwszych.

## 1. W skrócie

**Teza.** Obecnej JEPA nie brakuje lepszej ochrony przed kolapsem. Brakuje jej mechanizmu, który rozstrzyga, *co* trafi do reprezentacji. Dziś ma jeden kod, jeden nacisk i jeden horyzont, więc w kodzie zostaje jedna rzecz: ta, na którą świeża sieć reaguje najsilniej. Mózg ma wiele obszarów, każdy z własnym źródłem sygnału, i uczy je w ustalonej kolejności.

**Pięć braków, od najważniejszego:**

1. Start uczenia jest loterią, bo kara rozstrzyga o treści, zanim predyktor zacznie działać (exp15, exp16).
2. Jeden kod mieści jedną rzecz. Potrzeba wielu kodów, każdy z własnym powodem istnienia (exp19, exp20).
3. Treść obecna w kodzie nie jest używana przez predyktor i planer (exp21, exp22).
4. Model nie ma pamięci, a nasz najlepszy wniosek może od tego zależeć (exp18).
5. Dane są losowe i nieograniczone, więc wydajności w ogóle nie mierzymy (exp24).

**Co zrobić najpierw.** Komendy z rozdziału 5 nie wymagają zmian w kodzie i zajmą ok. 2 godzin. Potem exp15, exp16 i exp18, bo od nich zależy kształt reszty.

## 2. Pojęcia

- **Kod**: 64 liczby, na które enkoder zamienia klatkę. **Predyktor** z kodu i akcji przewiduje kod następnej klatki.
- **Kolaps**: każda klatka dostaje ten sam kod. **Kara** (regularyzator) temu zapobiega. Standardowa to **SIGReg**, `vicreg` i `var` to zamienniki. Kara „po batchu" porównuje różne epizody, kara „wewnątrz epizodu" (`centered`) widzi tylko to, co się w epizodzie zmienia.
- **Kotwica**: dodatkowe zadanie, którego celu sieć nie może sobie sama wybrać. Kotwica akcji: z dwóch kolejnych kodów odgadnij ruch. Kotwica wartości: z kodu odgadnij nagrodę. Kotwica jest **martwa**, gdy jej błąd stoi na poziomie „zawsze zgaduj średnią".
- **Faza wstępna**: 1000 kroków, w których uczą same kotwice.
- **Świat**: agent (kropka sterowana akcją), nieruchome losowe **tło**, **dystraktor** (kropka lecąca własnym torem), **ściana** z drzwiami. Świat `traps` ma wszystko naraz.
- **Udział**: jaka część zmienności kodu zależy od danej rzeczy. **R²**: jak dokładnie da się ją z kodu odczytać (1 idealnie, 0 wcale).
- **Seed**: numer losowania wag i danych.
- **`wall_skill`**: jaką część zatrzymań na ścianie przewiduje predyktor.

## 3. Co wiemy

### 3.1. Ustalenia z eksperymentów

| # | Ustalenie | Podstawa | Pewność |
|---|---|---|---|
| 1 | Jeden kod i jedna kara bez kotwic, kamera nieruchoma: w kodzie zostaje dokładnie jedna rzecz | 140 runów na 140 | wysoka |
| 2 | O tym, która, decyduje pierwsze ok. 150 kroków z 6000. Potem kod się zatrzaskuje, nawet na gorszym rozwiązaniu | exp6, exp14 (zmiana rozmiaru kropek przestawiła zwycięzcę 8 na 8) | wysoka |
| 3 | Loteria „agent albo dystraktor" jest cechą SIGReg. Przy `var` i `vicreg` agent wygrywa 10 na 10, przy SIGReg 8 na 12 | exp2, exp10 | dobra |
| 4 | Kotwica o wadze 1 dodana od początku bywa martwa. Żyje, gdy po 100–200 krokach zostało co najmniej ok. 0,6% agenta w kodzie | 8 runów | średnia |
| 5 | Faza wstępna zadziałała w każdym runie | 18 na 18 | wysoka |
| 6 | Kamera jadąca z agentem usuwa pułapkę tła i dystraktora bez kotwic (w `traps` planowanie 91% zamiast 2–3%). Ścianę wprowadza tylko tam, gdzie nie ma tła (R² 0,95); w `traps` nie (R² 0,00) | exp12, exp13, po 2 seedy | dobra |
| 7 | Przy nieruchomej kamerze i w `traps` ścianę wprowadza sygnał wartości | exp11, exp13 | dobra |
| 8 | Treść głowicy wyznacza horyzont przewidywania, a nie głębokość. Daleki horyzont zostawia tylko najwolniejszą rzecz | exp4, exp9 | dobra |
| 9 | Ściana w kodzie nie znaczy, że model jej używa | 41 runów, korelacja 0,73 | dobra |
| 10 | Sama kotwica wartości, bez żadnej kary, daje w świecie z tłem kod z samym agentem | 4 runy na 4, planowanie 83–100% | średnia |

### 3.2. Trzy nowe obliczenia

**Czemu SIGReg wycina słabszy składnik.** Na sztucznych kodach złożonych z silnego i słabego składnika policzono, jak mocno każda kara pcha oba do wzrostu. Liczba to przewaga dla słabszego (1 = brak preferencji), przy skali kodu 0,1–0,3, czyli takiej jak w nieuczonej sieci (0,28).

| Kara | Przewaga dla słabszego |
|---|---|
| SIGReg | 1,0–1,2 |
| `var` | 1,25–1,55 |
| `vicreg` | 1,3–3,5, a od skali 0,3 spycha silny składnik w dół |
| VISReg (niesprawdzona u nas) | ponad 6 albo spycha silny składnik w dół |

SIGReg wzmacnia oba tak samo, więc różnica w reakcji sieci rośnie wykładniczo. Pozostałe kary liczą skalę osobno dla każdej liczby kodu i tę różnicę tłumią. Pasuje to do kroku 50, w którym agent ma 1–25% kodu przy SIGReg i 12–43% przy pozostałych. To wyjaśnienie jest hipotezą; sprawdza ją exp15.

**Co ogranicza planowanie przy ścianie.** Model idealny, bez sieci, 2048 prób, wynik tylko dla prób ze ścianą na drodze (14%):

| Planer | Zna ścianę | Nie zna ściany |
|---|---|---|
| obecny, 6 kroków naprzód | 55% | 36% |
| 15 kroków naprzód | 59% | 42% |
| 15 kroków, 4 razy więcej planów, 2 razy więcej iteracji | 64% | 39% |
| obecny, z celem pośrednim „drzwi" | 94% | 93% |

Cel pośredni daje dwa razy więcej niż nauczenie modelu ściany (39 wobec 19 punktów). Był tu podany z zewnątrz, więc to górna granica.

**Cena wypełniacza.** Runy, w których kod trzyma tylko agenta (bez kotwic, chyba że zaznaczono):

| Metoda | Runy | Planowanie | Efektywny wymiar kodu |
|---|---|---|---|
| `var` | 5 | 100% | 2 |
| SIGReg wewnątrz epizodu | 4 | 100% | 15 |
| SIGReg z kotwicą akcji o wadze 100 | 15 | 99,6% | 21 |
| SIGReg | 26 | 94,1% | 23 |
| `vicreg` | 5 | 92,2% | 56 |
| mieszanka dwóch kar | 4 | 75,8% | 22 |

Tam, gdzie zmierzono też planowanie z celem na samej pozycji agenta (`var`, `vicreg` i 4 runy SIGReg), wynosi ono 100%. Zawodzi więc odległość w kodzie, a nie model ruchu. Sam wymiar tego nie tłumaczy (21 i 22 dają 99,6% i 75,8%).

### 3.3. Poprawki do wcześniejszych wniosków

- **Próg 62% dla użycia ściany** jest mniej pewny. U modelu idealnego, któremu osłabiono przewidywanie zatrzymań, sukces rośnie stopniowo (30% → 38%, 70% → 44%, 90% → 50%), bez skoku. Powyżej progu było tylko 6 runów.
- **Sygnał wartości był hojny.** Nagroda „minus odległość do drzwi" prawie wprost podaje położenie ściany. Trzeba sprawdzić sygnał rzadki, taki jak w naturze.
- **Kamera była idealna.** Zna dokładną pozycję agenta. Nie wiadomo, jak luźne może być to sprzężenie.
- **Dwa seedy to za mało.** Metoda zawodząca w 20% przypadków przejdzie 4 seedy bez porażki z prawdopodobieństwem 41%, a 8 seedów z 17%.

## 4. Co już zrobili inni

Kolumna „Źródło": **T** = przeczytane bezpośrednio w tekście, **R** = z raportu pomocniczego agenta, który czytał pracę częściowo, **S** = tylko streszczenie.

| Praca | Co z niej bierzemy | Źródło |
|---|---|---|
| [Mały ruch w dużym kadrze, 2610.03137](https://arxiv.org/abs/2610.03137) | Predykcja + SIGReg gubi agenta także w dużej skali (3 z 1200 prób). Kotwica akcji daje 35%. Siła SIGReg nie jest przyczyną | T |
| [Delta-JEPA, 2606.31232](https://arxiv.org/abs/2606.31232) | Kotwica akcji na *różnicy* kodów wystarcza zamiast kary | T |
| [Tryby niestabilne, 2610.07540](https://arxiv.org/abs/2610.07540) | Dowód liniowy: optimum kary może nie zawierać części sterowalnej. Kotwica na oknie kilku kroków to naprawia | T |
| [Sensorimotor World Models, 2606.20104](https://arxiv.org/abs/2606.20104), [No Gaussian Required, 2608.17542](https://arxiv.org/abs/2608.17542) | Kotwica akcji jako jedyna ochrona przed kolapsem działa, ale gubi rzeczy słabo sterowane: orientacja klocka R² 0,51 wobec 0,79 | R |
| [LAIF, 2612.01141, rozdz. 10.37–10.38](https://arxiv.org/abs/2612.01141) | Stałe tło obniża LeWM w TwoRoom ze 100% do 31%. Człon „kowariancja przyszłych kodów z przeszłymi akcjami" podnosi do 73%. W modelu liniowym cecha o dużej wariancji prowadzi na starcie, nawet jeśli nie jest optymalna. **Wyniki wytworzone przez modele językowe, bez recenzji** | T (te wpisy) |
| [Drive vs. Decay, 2610.02344](https://arxiv.org/abs/2610.02344) | Cecha wychodzi z kolapsu, gdy jej napęd przewyższa zanik. Liczba takich cech ogranicza wymiar kodu | R |
| [MotionJEPA, 2609.23881](https://arxiv.org/abs/2609.23881) | Przewidywanie kodu *różnicy obrazów* zachowuje to, co się rusza, bez akcji | R |
| [Feature suppression, 2612.16728](https://arxiv.org/abs/2612.16728) | JEPA tłumi cechy trudniejsze. Pomaga zadanie „czy ten fragment jest trudny do przewidzenia" | R |
| [VISReg, 2606.02572](https://arxiv.org/abs/2606.02572), [PolarReg, 2611.31216](https://arxiv.org/abs/2611.31216) | Kary rozdzielające skalę i kształt. PolarReg dochodzi na ImageNet-1k do wyniku LeJEPA w 4,7 raza mniej epok | R |
| [SCALE, 2608.16287](https://arxiv.org/abs/2608.16287) | Stan da się odczytać z kodu, a prawie nie wpływa na odległość używaną przez planer | R |
| [When Low Prediction Error Misleads Planning, 2610.05550](https://arxiv.org/abs/2610.05550) | Dla planowania liczy się, czy model rozróżnia skutki *różnych* akcji, a nie średni błąd | R |
| [HWM, 2604.03208](https://arxiv.org/abs/2604.03208), [H-JEPA, 2610.06805](https://arxiv.org/abs/2610.06805) | Dwa poziomy planowania: Push-T na 75 krokach 17% → 61%. Wyższe poziomy gubią szybkie cechy | R |
| [Short Hops, Long Plans, 2612.11606](https://arxiv.org/abs/2612.11606) | Cele pośrednie z grafu zapamiętanych klatek, bez uczenia: LeWM w PushT na 75 krokach 18% → 74% | R |
| [SD-JEPA, 2605.31111](https://arxiv.org/abs/2605.31111) | Sam podział kodu na części nie poprawia planowania | R |
| [EpicWorldModel](https://neurips.cc/virtual/2026/poster/150907) | Ciekawość wbudowana w planowanie, do 22% zysku | S |
| [Curious Replay, 2306.15934](https://arxiv.org/abs/2306.15934) | Powtarzanie źle przewidzianych doświadczeń: Crafter 19,4 wobec 14,5 | S |

**Co z tego wynika dla nas.**

- Nowe **nie jest** już to, że predykcja z SIGReg gubi agenta i że naprawia to kotwica akcji.
- W czytanych pracach **nie ma**: momentu rozstrzygnięcia i jego przyczyny, loterii seedów zależnej od kształtu kary, progu martwej kotwicy, fazy wstępnej ani rzeczy nieruchomych, ale ważnych. Nie są też znane harmonogramy włączania SIGReg (jedno wyszukiwanie, bez wyniku). Przegląd nie jest wyczerpujący.

## 5. Od czego zacząć: komendy bez zmian w kodzie

28 runów, ok. 2 godzin na karcie, na której powstały dotychczasowe wyniki (mediana ok. 4,2 minuty na run). Wszystkie dziewięć komend przeszło na Macu test 20-krokowy na jednym seedzie. Test sprawdza tylko, czy kod działa.

```bash
# A. Czy wystarczą dwa składniki: ruchoma kamera i sygnał wartości (4 runy)
uv run python -m jepalab.run exp13 --seeds 0 1 --only traps-baseline --set world.egocentric=True reward_w=1 --out results_trapsego_value
uv run python -m jepalab.run exp13 --seeds 0 1 --only traps-recipe-noprime --set world.egocentric=True --out results_trapsego

# B. Gondola: enkoder ogląda film z ruchomej kamery, ale nie zna akcji (4 runy)
uv run python -m jepalab.run exp1 --seeds 0 1 2 3 --only static-posthoc --set world.egocentric=True --out results_gondola

# C. Czy kara jest w ogóle potrzebna, gdy są kotwice (8 runów)
uv run python -m jepalab.run exp1 --seeds 0 1 2 3 --only static-none-idm --set idm_w=10 --out results_none_idm10
uv run python -m jepalab.run exp13 --seeds 0 1 2 3 --only traps-recipe-noprime --set reg_kind=none idm_w=10 --out results_recipe_noreg

# D. Czy ślad agenta na starcie jest przyczyną życia kotwicy (4 runy)
uv run python -m jepalab.run exp10 --seeds 2 3 --only static-vicreg-reward --set world.agent_radius=3.0 --out results_vicreg_agentbig
uv run python -m jepalab.run exp10 --seeds 0 1 --only static-vicreg-reward --set world.agent_radius=0.8 --out results_vicreg_agentsmall

# E. Siła kary i granica dla `var` (8 runów)
uv run python -m jepalab.run exp2 --seeds 1 3 5 11 --only moving-baseline --set reg_w=0.02 --out results_regw002
uv run python -m jepalab.run exp14 --seeds 0 1 2 3 --only moving-distractorbig --set reg_kind=vicreg cov_w=0 --out results_var_big
```

| Grupa | Przewidywanie (pewność) | Co zmieni wynik |
|---|---|---|
| A | ściana w kodzie, R² co najmniej 0,8 (65%) | przepis skraca się do dwóch składników |
| B | agent w kodzie, R² co najmniej 0,95 (70%) | liczy się to, że własny ruch dominuje na obrazie, a nie to, że model zna akcję |
| C | agent w kodzie 4 na 4 w pierwszej komendzie (70%); w drugiej agent i ściana (55%) | jeśli tak, kody z exp19 mogą obyć się bez kary |
| D | duża kropka ożywia kotwicę, mała ją gasi (70%) | reguła śladu staje się przyczyną, a nie korelacją |
| E | słabszy SIGReg nie pomaga (65%); `var` nadal wybiera agenta (50%) | rozdziela siłę kary od jej kształtu |

## 6. Eksperymenty

Zmiana w kodzie: **S** = jedna funkcja lub opcja, **M** = nowy moduł albo tryb, **L** = przebudowa modelu lub planera. Procenty przy przewidywaniach to subiektywna ocena.

### Etap 0. Narzędzia (gotowe)

1. **Zapis wag modelu** w `weights/`, poza gitem. Nową miarę da się odtąd policzyć bez ponownego uczenia.
2. **Miara geometrii** (`plan_rank_encoded`): czy odległość w kodzie ustawia plany w tej samej kolejności co odległość w świecie.
3. **Miara modelu ruchu** (`plan_rank_predicted`): to samo dla kodów przewidzianych. Różnica obu pokazuje, czy zawodzi kod, czy predyktor.
4. **Skończony zbiór danych** (`train_episodes`) i moment rozstrzygnięcia treści kodu (`settled_at`). Dotąd jeden run widział 384 000 epizodów, każdy raz.

### Etap 1. Naprawić start

#### exp15. Kto dostaje głos pierwszy

- **Pytanie.** Czy loterię usuwa kara licząca skalę osobno dla każdej liczby albo predyktor, który umie używać akcji, zanim kara zacznie działać?
- **Warunki.** Świat z dystraktorem, seedy 1, 3, 5, 11 (SIGReg przegrywa na każdym):
  - `visreg`: kara z osobną skalą i kształtem;
  - `ramp`: SIGReg narasta od 0 do pełnej wagi przez 500 kroków;
  - `pred-first`: 300 kroków uczy się tylko predyktor na zamrożonym losowym enkoderze, potem zwykłe uczenie.
  - Dodatkowo świat z tłem: `visreg` z kotwicą akcji i z kotwicą wartości, waga 1.
- **Przewidywanie.** `visreg` daje agenta 4 na 4 (65%), `pred-first` co najmniej 3 na 4 (60%), `ramp` nie wiem (możliwy kolaps na początku). W świecie z tłem `visreg` ożywia kotwicę (45%).
- **Obala.** `visreg` przegrywa na 2 lub więcej seedach: przyczyną nie jest wyrównywanie skali.
- **Mózg.** Neurony regulują swoją aktywność każdy z osobna (plastyczność homeostatyczna).
- **Koszt.** 20 runów, ok. 1 h 25 min. Zmiana S.

#### exp16. Kotwica, która nie może umrzeć

- **Pytanie.** Kotwica umiera, bo jej czytnik (mała sieć) uczy się ignorować kod. Czy pomoże czytnik wyliczany wzorem, zawsze najlepszy dla bieżącego kodu?
- **Warunki.** Światy z tłem i `traps` bez fazy wstępnej, waga 1, seedy 0–3:
  - `ridge`: akcja przewidywana regresją liniową z różnicy kodów, liczoną od nowa w każdym kroku;
  - `delta`: zwykły czytnik, ale czyta różnicę kodów;
  - `delta-window`: różnica na oknie 3 kroków, do odgadnięcia wszystkie 3 akcje.
  - Punkt odniesienia już jest: zwykła kotwica o wadze 1 w świecie z tłem, martwa 4 na 4.
- **Przewidywanie.** `ridge` żyje 4 na 4 (75%), `delta` co najmniej 3 na 4 (55%).
- **Obala.** `ridge` martwy na 2 lub więcej seedach: przyczyną nie jest czytnik.
- **Uwaga.** Najbliższy znany krewny to człon kowariancji z LAIF. Tam pomagała też waga malejąca do zera, co pasuje do naszej fazy wstępnej. Taką kotwicę zadowala bardzo mały ślad agenta, więc trzeba od razu mierzyć geometrię.
- **Drugi krok.** Waga dobierana automatycznie: rośnie, gdy kotwica stoi, maleje, gdy żyje. Usuwa to strojenie, bo próg leży w każdej pracy gdzie indziej.
- **Koszt.** 24 runy, ok. 1 h 40 min. Zmiana S.

#### exp17. Gondola i luźna kamera

- **Pytanie.** Czy liczy się własne działanie, czy tylko to, że obraz się rusza? I jak silne musi być sprzężenie kamery z agentem?
- **Warunki.** Świat z tłem, zwykła metoda, 4 seedy:
  - kamera podąża za agentem w 25%, 50% i 75% (0% i 100% już są);
  - kamera błądzi sama, niezależnie od agenta, z ruchem o tej samej wielkości.
- **Przewidywanie.** Agent wchodzi do kodu już przy 25–50% (60%). Przy kamerze błądzącej kod zajmuje ruch kamery, a nie agent (75%).
- **Mózg.** Kocięta Helda i Heina: ten sam obraz, ale tylko jedno porusza się samo.
- **Koszt.** 16 runów, ok. 1 h 10 min. Zmiana S.

### Etap 2. Sprawdzić, czy wniosek przetrwa pamięć

#### exp18. Dwie klatki zamiast jednej

- **Pytanie.** Twierdzimy, że sam cel JEPA woli agenta od dystraktora. Może to jednak wynikać tylko z tego, że z jednej klatki nie widać kierunku dystraktora. Co się stanie, gdy będzie go widać?
- **Warunki.** Świat z dystraktorem, enkoder widzi klatkę bieżącą i poprzednią, 4 seedy: `var`, `vicreg`, SIGReg oraz `var` z kotwicą akcji. Ostatni warunek od razu sprawdza, czy sygnał z zewnątrz ratuje agenta.
- **Przewidywanie.** Dystraktor wygrywa na większości seedów także przy `var` i `vicreg` (60%).
- **Jeśli tak.** Dobra preferencja JEPA była skutkiem ślepoty. Sygnały ważności (akcja, wartość) stają się wtedy konieczne, a nie pomocnicze, bo każdy poważny model ma pamięć.
- **Jeśli nie.** Wniosek z exp10 jest dużo mocniejszy.
- **Koszt.** 16 runów, ok. 1 h 15 min. Zmiana M.

### Etap 3. Wiele kodów

#### exp19. Obszary: każdy kod ma własnego nauczyciela

- **Pytanie.** Czy kilka rzeczy zmieści się w reprezentacji bez fazy wstępnej, jeśli każda ma osobny kod?
- **Budowa.** Predyktor czyta wszystkie trzy i przewiduje każdy, z błędem liczonym względem skali danego kodu:
  - kod **działania** (16 liczb): tylko kotwica akcji, bez kary;
  - kod **wartości** (16 liczb): tylko kotwica wartości, bez kary;
  - kod **świata** (32 liczby): kara wewnątrz epizodu, bez kotwic.
- **Dlaczego ma działać.** Kod bez kary nie ma powodu brać tła, bo jedynym źródłem jego zmienności jest kotwica. Ustalenie nr 10 pokazuje to dla wartości. Komendy C sprawdzą to dla akcji.
- **Warunki.** Świat `traps`, 4 seedy: trzy kody; te same kotwice na jednym kodzie (kontrola); trzy kody bez kodu świata.
- **Przewidywanie.** Agent w kodzie działania 4 na 4 (70%), ściana w kodzie wartości 4 na 4 (65%), dystraktor w kodzie świata (75%).
- **Obala.** Kody trzymają to samo albo te z kotwicami się zapadają.
- **Ryzyko.** Kody bez kary mają bardzo małą skalę (w exp1 było to ok. 0,02), więc bez normalizacji znikną w planowaniu.
- **Koszt.** 12 runów, ok. 50 min. Zmiana M.

#### exp20. Kolejny kod dostaje tylko resztę

- **Pytanie.** Czy zasadę „zwycięzca bierze wszystko" da się zamienić w metodę wydobywania rzeczy po kolei, bez etykiet i bez akcji?
- **Budowa.** Drugi kod dostaje nagrodę za zmienność tylko w tej części, której nie da się przewidzieć z pierwszego. Potrzebny jest predyktor nieliniowy, bo SIGReg wypełnia kod także pochodnymi tej samej rzeczy.
- **Warunki.** Świat z dystraktorem i `traps` z karą wewnątrz epizodu, 4 seedy: dwa kody z odejmowaniem i dwa kody bez niego (kontrola).
- **Przewidywanie.** Pierwszy kod bierze jedną kropkę, drugi drugą (60%). Bez odejmowania oba biorą tę samą (70%).
- **Ograniczenie.** Nie zadziała na nieruchome tło przy karze po batchu. Tło to 192 niezależne liczby, więc starczy go na wiele kodów.
- **Ryzyko.** Układ „jedna sieć zwiększa resztę, druga ją zmniejsza" bywa niestabilny.
- **Mózg.** Kodowanie predykcyjne: dalej idzie tylko to, czego nie przewidziano. Regułę odejmowania dla pojedynczych neuronów zna się od lat 80. (Sanger).
- **Koszt.** 16 runów, ok. 1 h 10 min. Zmiana M.

To pomysł o największym potencjale i jednocześnie najmniej pewny.

### Etap 4. Od obecności do użycia

#### exp21. Dotyk i powtarzanie zaskoczeń

- **Pytanie.** Ściana zatrzymuje agenta w 3–4% kroków, więc predyktor ma mało przykładów. Czy pomoże osobny zmysł albo częstsze wracanie do zaskakujących zdarzeń?
- **Warunki.** Świat ze ścianą, kara wewnątrz epizodu, 4 seedy:
  - `touch`: model przewiduje z kodu i akcji, czy nastąpi zderzenie; nagrody brak;
  - `replay`: połowa każdej paczki to epizody o największym błędzie przewidywania;
  - `touch-replay`: oba naraz;
  - `value-replay`: dotychczasowy sygnał wartości z powtarzaniem;
  - `value-sparse`: nagroda tylko w pobliżu drzwi, zero wszędzie indziej.
- **Przewidywanie.** `touch` daje ścianę w kodzie bez nagrody (70%). `value-replay` podnosi `wall_skill` ponad 0,62 na co najmniej 3 seedach z 4 (50%). `value-sparse` wprowadza ścianę słabiej niż gęsta nagroda (60%).
- **Ocena.** Patrzeć na `wall_skill`, a nie na planowanie. Obecny planer pozwala zyskać na wiedzy o ścianie najwyżej 19 punktów w 14% prób.
- **Mózg.** Zgodność między zmysłami oraz odtwarzanie doświadczeń w hipokampie według ich użyteczności.
- **Koszt.** 20 runów, ok. 1 h 25 min. Zmiana S–M.

#### exp22. Planowanie na tym, co ważne, z celami pośrednimi

- **Część A, metryka.** Planer liczy odległość tylko w tych kierunkach kodu, które ruszają się pod wpływem akcji. Kierunki wyznacza regresja, bez etykiet.
  - Test: runy, w których prawdziwa pozycja agenta poprawia wynik. Kod EMA: 5–19% → 64–91%. Kontrola nadzorowana w `traps`: 57–78% → 91%.
  - Przewidywanie: odzyskuje co najmniej połowę tej różnicy (65%).
- **Część B, cele pośrednie.** Graf zapamiętanych klatek: model planuje tylko krótkie odcinki między nimi. Drugi krok to kod o dalekim horyzoncie, który sam proponuje cele.
  - Przewidywanie: w próbach ze ścianą sukces przekracza 70% (65%). Dziś najlepsze konfiguracje mają ok. 50%.
- **Mózg.** Cel jako kilka ważnych zmiennych, a nie cały zapamiętany obraz. Komórki reagujące na granice względem ciała opisano u gryzoni; pasuje to do tego, że ruchoma kamera ułatwia modelowi ścianę.
- **Koszt.** Ok. 8 runów i oceny na zapisanych wagach (wymaga etapu 0). Zmiana M, a kod o dalekim horyzoncie L.

### Etap 5. Uczyć się wydajniej

#### exp23. Ćwiczenie przed doświadczeniem

- **Pytanie.** Czy fazę wstępną można przeprowadzić na danych wymyślonych, tak jak mózg przed otwarciem oczu?
- **Warunki.** Świat z tłem, 4 seedy: faza wstępna w pustym świecie z samym agentem; faza wstępna w pustym świecie z losowymi, zmiennymi wzorami. Potem zwykłe uczenie bez kotwic.
- **Przewidywanie.** Pusty świat nie wystarczy, bo enkoder nigdy nie widział tła i zareaguje na nie silnie (55%). Z losowymi wzorami agent zostaje w kodzie (65%).
- **Znaczenie.** Jeśli zadziała, treść reprezentacji da się ustawić tanią symulacją, zanim zacznie się drogie uczenie.
- **Koszt.** 8 runów, ok. 35 min. Zmiana S.

#### exp24. Mało danych i własny wybór danych

- **Część A, krzywa danych.** 250, 1000, 4000 i 16 000 epizodów w kółko. Zwykła metoda, pełny przepis i zwycięzca z etapów 1–3, po 2 seedy. Wynik: najmniejszy zbiór, przy którym planowanie przekracza 90%.
- **Część B, ciekawość.** Przy stałym budżecie epizodów model wybiera ciągi akcji. Porównanie: losowe, o największym błędzie, o największym *postępie* w uczeniu.
  - Test pułapki: obiekt błądzący losowo jest zawsze zaskakujący i nie da się go nauczyć. Wybór według błędu powinien w nim utknąć, a według postępu nie (65%).
  - Przewidywanie: ciekawość podnosi udział zderzeń ze ścianą z 3–4% do ponad 10% (60%).
- **Mózg.** Niemowlęta patrzą najdłużej na rzeczy średnio zaskakujące, a czas patrzenia zależy od postępu w uczeniu.
- **Koszt.** Ok. 40 runów, ok. 3 h. Zmiana M.

### Etap 6. Większa skala

#### exp25. Przeniesienie na LeWorldModel

- **Kiedy.** Dopiero gdy wersja z etapów 1–3 spełni kryterium z rozdziału 7.
- **Gdzie.** Zadanie TwoRoom z wzorem tła stałym w epizodzie, 64×64 piksele, 4000 kroków. Punkt odniesienia z LAIF: 31% dla LeWM, 73% z członem kowariancji, 100% bez tła. Kod LeWM jest publiczny.
- **Co przenieść.** Najpierw jedną zmianę: tę z exp15 lub exp16, która wygra. Cały przepis dopiero potem.
- **Koszt.** Do zmierzenia jednym krótkim przebiegiem na docelowej karcie.

## 7. Cel i zasady oceny

**Cel dla świata `traps`**, wszystko naraz na 8 seedach z 8:

| Miara | Próg | Najlepszy dotychczasowy wynik |
|---|---|---|
| agent, R² | 0,99 | 1,00 (pełny przepis, 4 seedy) |
| ściana, R² | 0,90 | 1,00, ale z hojną nagrodą |
| `wall_skill` | 0,62 | 0,49–0,77 (z ruchomą kamerą 0,76–0,79, 2 seedy) |
| planowanie przy ścianie | 70% | 43%, z ruchomą kamerą 51% (cel na agencie) |
| dane | 96 000 epizodów, ¼ obecnych | nie mierzono |
| sygnały podające położenie wprost | brak | jest nagroda za odległość do drzwi |

**Zasady:**

1. Przewidywanie i warunek obalenia zapisane przed uruchomieniem.
2. Pilot na 4 seedach, wniosek na 8. Przy 4 seedach istotny jest tylko wynik 4 na 4 wobec 0 na 4 (p ≈ 0,03).
3. Podawać liczbę udanych seedów, a nie samą średnią. Wyniki są dwustanowe, więc średnia ukrywa loterię.
4. Jedna zmiana na warunek i kontrola, która tej zmiany nie ma.

**Punkty decyzji:**

- **Po exp15 i exp16:** jeśli któryś wariant działa 4 na 4 w obu światach, zastępuje fazę wstępną. Jeśli żaden, faza wstępna zostaje.
- **Po exp18:** jeśli pamięć oddaje kod dystraktorowi, exp19 staje się priorytetem, a exp20 schodzi niżej, bo wydobywa rzeczy bez pytania o ważność.
- **Po exp19 i exp20:** wybór jednej architektury wielu kodów. Dalej idzie tylko ona.

**Budżet.** exp15–exp24 to ok. 180 runów, ok. 13 godzin na karcie, plus ok. 40 runów potwierdzających. Czasy zakładają dzisiejsze tempo; warianty z wieloma kodami mogą być wolniejsze.

## 8. Mózg i JEPA: co ma odpowiednik, a czego brak

| Mechanizm w mózgu | JEPA dziś | U nas | Eksperyment |
|---|---|---|---|
| Aktywność spontaniczna przed doświadczeniem | losowy start | faza wstępna, na prawdziwych danych | exp23 |
| Każdy neuron pilnuje własnej aktywności | jedna kara na cały kod | `var` usuwa loterię | exp15 |
| Kopia własnego ruchu kształtuje percepcję | akcja tylko wchodzi do predyktora | kotwica akcji, bywa martwa | exp16, exp17 |
| Ruchomy czujnik | nagrania z cudzej kamery | kamera idealna | exp17 |
| Wiele obszarów, każdy z innym sygnałem uczącym | jeden kod | podział na dwa działa częściowo | exp19 |
| Dalej idzie tylko błąd przewidywania | brak | brak | exp20 |
| Zgodność zmysłów | brak | brak | exp21 |
| Odtwarzanie ważnych doświadczeń | losowe paczki | brak | exp21 |
| Pamięć robocza | krótka historia w predyktorze | jedna klatka | exp18 |
| Skale czasu rosnące w górę hierarchii | H-JEPA | exp4, exp9, bez działania | exp22 B |
| Własny wybór tego, na co patrzeć | gotowy zbiór danych | akcje losowe | exp24 |
| Oszczędność energii | kara każe wypełnić kod | nie sprawdzano | rozdział 9 |

Zestawienia w tabeli są analogiami. Nikt nie wykazał, że mózg liczy te funkcje straty, a świat 32×32 nie mówi, czy te składniki razem wystarczą do ludzkiego poziomu.

## 9. Pomysły na później

- **Koszt energii zamiast nakazu wypełniania.** Kara tylko za zerową zmienność plus mała opłata za aktywność. Powinna dać kod bez wypełniacza. W sieciach rekurencyjnych samo oszczędzanie energii prowadziło do kodowania predykcyjnego.
- **Ponowne otwarcie okresu krytycznego.** Gdy kotwica stoi, wylosować od nowa ostatnią warstwę enkodera. W uczeniu ze wzmocnieniem resetowanie ostatnich warstw leczy nadmierne przywiązanie do pierwszych doświadczeń. Test na znanej porażce: kotwica akcji dołączona w kroku 1000 (0 na 2).
- **Ruch oczu jako decyzja.** Model widzi mały wycinek i sam wybiera, dokąd patrzeć. Łączy exp17 z exp24.
- **Zgrubny wrodzony detektor.** Prosty wykrywacz ruchu wskazuje, gdzie skierować kamerę, i niczego nie wpisuje do kodu.
- **Uczenie przez obserwację innego agenta.** Drugi agent chodzi do drzwi, a model przewiduje jego cel.
- **Równowaga nacisków.** Hipoteza porządkująca: w kodzie mieści się tyle niezależnych rzeczy, ile jest niezależnych nacisków, tak jak w ekologii liczbę gatunków ogranicza liczba zasobów. Pasuje do 140 runów na 140, do podziału na dwa kody (4 na 4) i do dwóch rzeczy odczytywalnych naraz przy nagrodzie zależnej od obu (exp3, 9 na 9, choć przy najsilniejszej losowości druga zajmuje poniżej 1% kodu). Nie pasuje do EMA, gdzie bez kary współistnieją dwie rzeczy. Rozstrzygną exp19 i exp20.

**Czego nie robić teraz:**

- Dalszego strojenia siły SIGReg. Praca 2610.03137 sprawdziła trzykrotność w obie strony bez efektu; u nas wystarczy grupa E.
- Dalszego mieszania dwóch kar w jednym kodzie: 0 na 12, a planowanie najgorsze ze wszystkich.
- Większych sieci przed naprawieniem startu. Ten sam błąd występuje przy sieci ViT-Tiny i obrazach 224×224.

## 10. Źródła

Prace o JEPA i modelach świata są podlinkowane w rozdziale 4. Pozostałe:

- [LeJEPA, czyli skąd SIGReg (2511.08544)](https://arxiv.org/abs/2511.08544), [LeWorldModel (2603.19312)](https://arxiv.org/abs/2603.19312), [kod LeWorldModel](https://github.com/lucas-maes/le-wm)
- [Sobal i in. 2022, JEPA skupia się na wolnych cechach](https://arxiv.org/abs/2211.10831)
- [Littwin i in. 2024, jak JEPA unika zaszumionych cech](https://arxiv.org/abs/2407.03475)
- [Gulati i Nemenman 2026, wybór przykładów porównawczych decyduje o treści](https://arxiv.org/abs/2606.07770)
- [Gradient Starvation, cechy szybkie głodzą pozostałe](https://arxiv.org/abs/2011.09468)
- [Nikishin i in. 2022, przywiązanie do pierwszych doświadczeń](https://arxiv.org/abs/2205.07802)
- [EigenGame, odejmowanie kolejnych składowych i reguła Sangera](https://arxiv.org/abs/2010.00554)
- [Halvagal i Zenke 2023, plastyczność hebbowska z predykcyjną](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10620089/)
- [Ali i in. 2022, kodowanie predykcyjne z oszczędności energii](https://pmc.ncbi.nlm.nih.gov/articles/PMC9768680/)
- [Mattar i Daw 2018, odtwarzanie w hipokampie według użyteczności](https://pmc.ncbi.nlm.nih.gov/articles/PMC6203620)
- [Kidd i in. 2012, niemowlęta wybierają rzeczy średnio zaskakujące](https://pmc.ncbi.nlm.nih.gov/articles/PMC3359326)
- [Ge i in. 2021, fale w siatkówce ćwiczą widzenie ruchu](https://pmc.ncbi.nlm.nih.gov/articles/PMC8841103)
- Komórki kodujące granice względem ciała u gryzoni: [praca 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC7080648), [praca 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC7609058) (znane z wyników wyszukiwania)
- [Murray i in. 2014, skale czasu rosną w hierarchii kory](https://pubmed.ncbi.nlm.nih.gov/25383900/)
- [Held i Hein 1963, omówienie](https://www.simplypsychology.org/held-and-hein-1963.html)
