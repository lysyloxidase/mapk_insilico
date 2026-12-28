# MAPK: mechanistyczny eksperyment in silico (Apple Silicon)

Cel: porównać użyteczność czasowej historii pojedynczego markera z aktualnym panelem molekularnym i z powtórzeniami technicznymi, przy identycznej liczbie skalarnych obserwacji. Wszystkie dane w tym projekcie są syntetyczne. To nie jest narzędzie kliniczne, model skuteczności leku ani nowa zwalidowana metoda.

## Kompetencje AI/ML i LLM Engineering

- **AI/ML** — cechy z szeregów czasowych i paneli markerów, predykcja stanu i kontrastu, ExtraTrees i ridge, dobór schematu wyłącznie na walidacji, testy IID/OOD oraz sparowana ocena RMSE na nowych nasionach.
- **LLM Engineering** — asystent porównuje istniejące wyniki benchmarku. Model językowy zamienia pytanie po polsku lub angielsku na ustrukturyzowane wywołanie funkcji. Python pobiera dokładne wiersze CSV, oblicza metryki i podaje źródła. Tryb z dokładnymi filtrami działa offline. Zestaw ewaluacyjny obejmuje także pytania, dla których brak podstaw do odpowiedzi.

```bash
python results_assistant.py eval
python results_assistant.py compare --dataset sequential --generator Kholodenko \
  --objective contrast --noise 0.03 --scope overall \
  --reference protocol_early --alternative sequential
```

[Instrukcja, architektura i ewaluacja asystenta wyników](ai-ml-llm.md).

## Uruchomienie na macOS arm64

Zainstaluj natywny Python 3.11–3.13 (np. z python.org lub Miniforge arm64). Rozpakuj ZIP, przejdź w Terminalu do katalogu projektu. `uname -m` powinno zwrócić `arm64`. Sprawdź również architekturę Pythona (`python3 -c 'import platform; print(platform.machine())'`).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python experiment.py --train 900 --test 250 --seeds 2 --trees 60 --jobs 2 --out local_pilot
python summarize.py local_pilot
```

Po instalacji zależności eksperyment działa offline. Nie wymaga GPU, CUDA, MPS ani API. Kod testowano w środowisku Linux i macOS arm64. Wyniki mogą nieznacznie różnić się zależnie od wersji bibliotek, architektury i obliczeń zmiennoprzecinkowych.

## Zamrożony test na nowych losowaniach

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python experiment.py --train 2000 --test 600 --seeds 3 --seed-start 20 --trees 100 --jobs 1 --feedback 0.1 0.25 0.5 1 2 --noise 0 0.03 0.08 --out local_validation
python summarize.py local_validation
```

Opcja `--heterogeneity 0` usuwa zmienność parametrów kinetycznych, pozostawiając zmienność warunków początkowych i bodźców. Nie interpretuj tej modyfikacji jako eksperymentu empirycznego. Domyślna heterogeniczność to niezależny rozrzut logarytmiczny 0.15 dla 10 parametrów szybkości.

## Model i protokół

Źródło: B.N. Kholodenko (2000), Negative feedback and ultrasensitivity can bring about oscillations in the mitogen-activated protein kinase cascades, DOI: https://doi.org/10.1046/j.1432-1327.2000.01197.x ; model BioModels BIOMD0000000010 (https://github.com/biomodels/BIOMD0000000010); równania i parametry: https://morpheus.gitlab.io/model/m0002/ . Pięć niezależnych stanów po eliminacji trzech zmiennych za pomocą bilansów masy, 10 reakcji. Całkowite pule wynoszą 100, 300, 300 nM. Czas w sekundach. Krok RK4 = 2 s. Kontrola przez zmniejszenie kroku o połowę i DOP853 dla nominalnego przypadku. Nie jest to porównanie z zewnętrznym silnikiem SBML ani walidacja biologiczna.

Modyfikacje względem modelu źródłowego: losowe stany początkowe, lognormalne mnożniki szybkości, przedziałowo stały bodziec u(t) mnożący v1, modyfikacja siły sprzężenia oraz hipotetyczny mnożnik v7/v8 po 800 s. Ten mnożnik nie reprezentuje konkretnej dawki leku. Wszystkie modele otrzymują identyczny kontekst: cztery wcześniejsze wartości bodźca, znany przyszły bodziec i znany mnożnik szybkości. Cel: udział MAPK-PP w całkowitej puli MAPK po 900 i 1000 s, nie kontrast leczenia względem kontroli. Szum: niezależny addytywny Gaussian na ułamkach całkowitych pul (sigma = 0, .03, .08), nie procent aktualnej wartości. Predykcje ograniczono do [0,1]. Nie zakładamy, że ten szum dobrze opisuje konkretne RPPA.

Trening i test IID: niezależne trajektorie z tej samej hipotetycznej dystrybucji. Test OOD: regularne naprzemienne impulsy 0.52/1.48, a nie rzeczywiście nowe szlaki biologiczne. Wszystkie modele uczą się przyrostu względem aktualnego zaszumionego MAPK-PP. Modele ridge i ExtraTrees z ustalonymi hiperparametrami; bez strojenia na teście. Brak globalnej normalizacji przyszłymi pomiarami; standaryzacja w ridge tylko na treningu.

Strategie: current = MAPK-PP w 800 s; history3 = MAPK-PP w 600,700,800 s; panel3 = MKKK-P, MKK-PP, MAPK-PP w 800 s; repeat3 = trzy niezależnie zaszumione obserwacje tego samego MAPK-PP w 800 s; full_state = pięć zaszumionych stanów w 800 s. Baselines: persistence, train_mean, linear_trend. Oracle exact_parameters: prawdziwy stan i parametry, ta sama dynamika; kontrola numeryczna, nie konkurent ML. Oracle nominal_parameters: prawdziwy stan, nominalna kinetyka.

## Wyniki

`pilot/` – wykonane: 2 nasiona (0,1), 900 treningowych i po 250 testowych IID/OOD na nasiono, 2 siły sprzężenia, 3 poziomy szumu. 2800 niezależnie wylosowanych konfiguracji, ponownie symulowanych dla obu sił sprzężenia; szum i modele nie są niezależnymi biologicznymi replikacjami. `sensitivity/` – dodatkowe nasiona 10,11, pięć sił sprzężenia i jeden poziom szumu. `scores.csv` – wyniki dla każdego nasiona; `summary.csv` – RMSE z połączonych MSE; `paired_bootstrap.csv` – 1000 resamplingów trajektorii dla każdej pary i nasiona, warunkowo względem dopasowanego modelu (bez niepewności modelu biologicznego, bez korekty wielokrotnych testów); `oracle.csv` – kontrole mechanistyczne oraz średnia i SD celu; `run.json` – konfiguracja i kontrole numeryczne.

Wstępny wniosek: przy nominalnym sprzężeniu i szumie .03 historia MAPK-PP poprawia predykcję względem pojedynczego pomiaru i powtórzeń technicznych, ale aktualny panel 3 markerów jest lepszy. Przy małym sprzężeniu układ jest nasycony i historia niewiele wnosi. Skan siły sprzężenia nie izoluje przyczynowego wpływu sprzężenia od zmian rozkładu stanów i zakresu dynamiki. Równa liczba obserwacji nie oznacza równego kosztu. Wyniki dotyczą jednego generatora i nie generalizują automatycznie na prawdziwe komórki.

Kryterium dalszej pracy: na nowych nasionach i modelach z różną topologią sprawdzić, czy historia pomaga ponad powtórzenia techniczne i czy przewaga pozostaje po uwzględnieniu dynamicznego zakresu. Jeżeli panel jest konsekwentnie lepszy, nie twierdzić, że historia zastępuje markery. Przed wnioskami o farmakologii wprowadzić kontrfaktyczny symulowany kontrast pod identycznym stanem i parametrami.

## Wyniki walidacji na nowych losowaniach (20 grudnia 2026)

Test zakończył się pomyślnie. Wyniki w [`local_validation/`](../local_validation/) obejmują 9600 niezależnie wylosowanych konfiguracji (6000 treningowych oraz po 1800 testowych IID i OOD), symulowanych dla pięciu wartości sprzężenia, trzech poziomów szumu i dwóch modeli ML. Uruchomiono istniejący kod na macOS arm64 (Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0), zmieniając wyłącznie liczbę wątków ExtraTrees z 2 na 1 względem rekomendowanego polecenia. Kontrole numeryczne przeszły, a maksymalny błąd RMSE oracle z dokładnymi parametrami wynosi 3.8e-17.

Poniższa tabela przedstawia RMSE dla ExtraTrees, szumu 0.03 i horyzontu 200 s. Wyniki połączono po trzech nasionach. Niższa wartość oznacza dokładniejszą predykcję.

| Sprzężenie | Test | current | repeat3 | history3 | panel3 | full_state |
|---:|:---|---:|---:|---:|---:|---:|
| 0.1 | IID | 0.00212 | 0.00211 | 0.00214 | 0.00216 | 0.00213 |
| 0.25 | IID | 0.04176 | 0.03891 | 0.03790 | 0.02497 | 0.02487 |
| 0.5 | IID | 0.11411 | 0.10882 | 0.09016 | 0.05866 | 0.05958 |
| 1.0 | IID | 0.19230 | 0.19129 | 0.09728 | 0.07223 | 0.07181 |
| 2.0 | IID | 0.24670 | 0.24600 | 0.10023 | 0.07349 | 0.07279 |
| 1.0 | OOD | 0.20611 | 0.20401 | 0.10184 | 0.07182 | 0.07124 |

- Przy sprzężeniu 1 i 2 historia osiąga mniejszy RMSE niż powtórzenia techniczne we wszystkich 24 analizowanych kombinacjach szumu, horyzontu, podziału i modelu ML dla każdej siły sprzężenia. Panel osiąga mniejszy RMSE niż historia we wszystkich tych kombinacjach.
- Przy sprzężeniu 1, szumie 0.03, horyzoncie 200 s i ExtraTrees historia redukuje RMSE względem `repeat3` o 49.1% (IID) i 50.1% (OOD), zaś panel redukuje RMSE względem historii o 25.7% (IID) i 29.5% (OOD).
- Dla tego scenariusza IID różnica MSE (`repeat3` minus `history3`) jest dodatnia na każdym nasionie, a wszystkie trzy 95% przedziały bootstrap są powyżej zera. Różnica `panel3` minus `history3` jest ujemna na każdym nasionie, a wszystkie trzy przedziały są poniżej zera. Przedziały są warunkowe względem wytrenowanych modeli i generatora danych.
- Dla słabego sprzężenia wynik zależy od metody i szumu. Przy sprzężeniu 0.1 błędy są bardzo małe w wartościach bezwzględnych. Należy sprawdzić, czy korzyść z historii utrzymuje się po uwzględnieniu zakresu dynamiki i przy mocniejszym punkcie odniesienia opartym na średniej z powtórzeń.

Pełne wyniki są w [`summary.csv`](../local_validation/summary.csv), [`paired_bootstrap.csv`](../local_validation/paired_bootstrap.csv) i [`run.json`](../local_validation/run.json).

## Etap 2 — optymalizacja trzech obserwacji

Czy połączenie informacji czasowej i molekularnej pozwala lepiej przewidywać przyszłą aktywność MAPK-PP przy budżecie trzech skalarnych pomiarów?

1. Dodać strategię hybrydową obejmującą MAPK-PP w 700 i 800 s oraz MKK-PP w 800 s. Porównać ją z `history3`, `panel3` i `repeat3`. W analizie wrażliwości sprawdzić także MKKK-P zamiast MKK-PP i kilka odstępów czasowych. Wybór odstępu i markera przeprowadzić wyłącznie na danych treningowych i walidacyjnych.
2. Wzmocnić punkt odniesienia `repeat3` przez użycie średniej trzech pomiarów jako cechy i jako wartości bazowej przy predykcji przyrostu. Dodatkowo porównać wszystkie strategie w modelu przewidującym bezpośrednio wartość docelową.
3. Na nowych nasionach (np. 30–34) jako główny kontrast przyjąć hybryda–panel3, dla ExtraTrees, sprzężenia 1, szumu 0.03, horyzontu 200 s i testu IID. Podawać różnicę sparowanych MSE, RMSE i przedziały bootstrap na poziomie trajektorii dla poszczególnych nasion. OOD, pozostałe horyzonty, poziomy sprzężenia, szumu oraz ridge badać jako analizy dodatkowe.
4. Porównać względne błędy względem `train_mean` oraz straty w przedziałach dynamiki poprzedzającej interwencję (np. rozstęp prawdziwego MAPK-PP w 600–800 s). Progi przedziałów wyznaczyć na treningu. W wielu scenariuszach sprzężenia używać przedziałów o wspólnym zakresie. Taka analiza jest retrospektywna i pozwala ocenić rolę zakresu dynamiki, ale nie wystarcza do identyfikacji przyczynowego wpływu sprzężenia.

Jeżeli hybryda poprawi predykcję względem panelu, a kierunek efektu będzie zgodny na niezależnych nasionach i utrzyma się w dodatkowych scenariuszach, będzie to przesłanka do dalszej optymalizacji schematu pomiarów. W przeciwnym razie oszacować, kiedy historia jest przydatną alternatywą przy ograniczonej dostępności markerów.

### Implementacja eksperymentu hybrydowego

`hybrid_experiment.py` wykorzystuje dotychczasowe równania, generator trajektorii i kontrole numeryczne. Główna strategia `hybrid3` ma ustalony z góry marker i odstęp 100 s. Wariant `hybrid_selected` wybiera najlepszą z czterech kombinacji odstępu (100 lub 200 s) i markera (MKK-PP lub MKKK-P) według MSE dla horyzontu 200 s na ostatnich 20% trajektorii treningowych, po czym dopasowuje model do całego treningu. Testy IID i OOD pozostają oddzielne od wyboru strategii.

`repeat3_mean` wykorzystuje średnią z trzech powtórzeń jako jedną cechę wyliczoną z trzech skalarnych obserwacji. W trybie `residual` średnia jest też punktem odniesienia do predykcji przyrostu. Tryb `direct` przewiduje bezpośrednio wartości w 900 i 1000 s. Wszystkie strategie mają wspólne obserwacje tam, gdzie mierzą ten sam marker w tym samym czasie, oraz ten sam kontekst bodźców. Losowania szumu są wspólne także pomiędzy scenariuszami sprzężenia i poziomami szumu.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python hybrid_experiment.py --train 2000 --test 600 --seeds 5 --seed-start 30 --trees 100 --jobs 1 --feedback 1 --noise 0.03 --out hybrid_results
python summarize.py hybrid_results
```

Główne porównanie obejmuje `panel3` i `hybrid3` w trybie `residual` dla ExtraTrees, testu IID i horyzontu 200 s. Dodatnia różnica MSE (`mse_gain`) oznacza korzyść strategii z kolumny `alternative` względem `reference`. Nasiono jest zapisywane po zakończeniu wszystkich scenariuszy, więc ponowne uruchomienie tego samego polecenia wznawia obliczenia. W nowych eksperymentach o odmiennej konfiguracji należy wskazać inny katalog wynikowy.

- `scores.csv` i `summary.csv` zawierają RMSE oraz współczynnik względnej poprawy `skill = 1 - MSE / MSE(train_mean)`. Wartość 1 oznacza predykcję idealną, 0 wynik równy średniej treningowej, a wartość ujemna większy błąd względem tej średniej.
- `paired_bootstrap.csv` zawiera przedziały różnic MSE warunkowe względem modeli i generatora, a `selection.csv` wyniki wyboru wariantu hybrydowego na walidacji treningowej.
- `strata.csv` i `strata_summary.csv` zawierają wyniki w tercylach rozstępu MAPK-PP w 600–800 s, wyznaczonych na treningu dla sprzężenia 1 (lub pierwszej wartości z konfiguracji). Przy wielu wartościach sprzężenia porównanie obejmuje wspólny zakres wyznaczony przez przecięcie przedziałów od 5. do 95. percentyla treningowych rozstępów. Progi i wspólny zakres zapisano w `run.json`. Jeżeli przedziały nie mają wspólnej części, pliki analizy tercylowej nie zawierają wyników, a w `run.json` wspólny zakres ma wartość `null`. To analiza retrospektywna, korzystająca z prawdziwej, bezszumowej dynamiki jedynie do grupowania wyników.

### Wyniki eksperymentu hybrydowego (21 grudnia 2026)

Wykonano pięć powtórzeń (nasiona 30–34) dla nominalnego sprzężenia 1 i szumu 0.03. Wylosowano 16 000 nowych konfiguracji, w tym 10 000 treningowych, 3000 testowych IID i 3000 OOD. Kontrole numeryczne przeszły. Wszystkie strategie oceniono na tych samych trajektoriach testowych.

RMSE dla ExtraTrees i horyzontu 200 s, po połączeniu wyników pięciu nasion.

| Tryb | Test | repeat3_mean | history3 | hybrid3 | hybrid_selected | panel3 | full_state |
|:---|:---|---:|---:|---:|---:|---:|---:|
| residual | IID | 0.18148 | 0.09022 | 0.07895 | 0.07591 | 0.06958 | 0.06884 |
| residual | OOD | 0.19983 | 0.09923 | 0.08438 | 0.07706 | 0.06985 | 0.06881 |
| direct | IID | 0.18192 | 0.09342 | 0.07861 | 0.07805 | 0.06884 | 0.06897 |
| direct | OOD | 0.19870 | 0.10157 | 0.08240 | 0.08014 | 0.06872 | 0.06882 |

W głównym porównaniu (`residual`, ExtraTrees, IID, 200 s) history3 zmniejsza RMSE względem `repeat3_mean` o 50.3%, a ustalona hybryda zmniejsza RMSE względem historii o 12.5%. Panel ma RMSE niższy od ustalonej hybrydy o 11.9%. Wszystkie pięć sparowanych 95% przedziałów bootstrap potwierdza kierunek każdej z tych trzech różnic. Wynik jest zgodny również w trybie bezpośrednim.

Selekcja na danych treningowych preferowała MKKK-P w każdym z pięciu nasion dla ExtraTrees w trybie przyrostu. Wybrany wariant hybrydowy uzyskał RMSE 0.07591 w porównaniu z 0.06958 dla panelu. Na czterech nasionach 95% przedział różnicy MSE wskazuje przewagę panelu, a na piątym obejmuje zero.

Analiza w tercylach dynamiki poprzedzającej interwencję (ExtraTrees, IID, 200 s, tryb przyrostu) pokazuje niższy RMSE historii względem uśrednionych powtórzeń oraz niższy błąd panelu względem obu hybryd w każdym tercylu.

| Rozstęp przed interwencją | n | repeat3_mean | history3 | hybrid3 | hybrid_selected | panel3 |
|:---|---:|---:|---:|---:|---:|---:|
| Niski | 1012 | 0.17656 | 0.11649 | 0.09710 | 0.09760 | 0.08490 |
| Średni | 970 | 0.15672 | 0.07993 | 0.07585 | 0.06376 | 0.06286 |
| Wysoki | 1018 | 0.20655 | 0.06640 | 0.05928 | 0.06031 | 0.05776 |

Pierwotna hipoteza o przewadze hybrydy nad panelem nie uzyskała potwierdzenia w głównym scenariuszu. Hybryda zachowuje jednak część korzyści panelu, mierząc tylko dwa rodzaje markerów. Kolejnym pytaniem jest wartość historii w sytuacji ograniczonej dostępności markerów i przy przewidywaniu symulowanego kontrastu interwencji.

Pliki wynikowe znajdują się w [`hybrid_results/summary.csv`](../hybrid_results/summary.csv), [`hybrid_results/paired_bootstrap.csv`](../hybrid_results/paired_bootstrap.csv), [`hybrid_results/selection.csv`](../hybrid_results/selection.csv) oraz [`hybrid_results/strata_summary.csv`](../hybrid_results/strata_summary.csv).

![Porównanie strategii pomiarowych dla pięciu nasion](../hybrid_results/primary_comparison.png)

### Analiza wrażliwości eksperymentu hybrydowego

Powtórzono eksperyment na dwóch z pięciu nasion głównych (30 i 31) dla sprzężenia 0.5, 1 i 2 oraz szumu 0.03 i 0.08. Ten etap jest analizą eksploracyjną z ponownym użyciem trajektorii i nie stanowi niezależnej replikacji.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python hybrid_experiment.py --train 2000 --test 600 --seeds 2 --seed-start 30 --trees 100 --jobs 1 --feedback 0.5 1 2 --noise 0.03 0.08 --out hybrid_sensitivity
python summarize.py hybrid_sensitivity
```

| Sprzężenie | Szum | repeat3_mean | history3 | hybrid3 | hybrid_selected | panel3 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.03 | 0.10441 | 0.08748 | 0.06196 | 0.06196 | 0.05864 |
| 0.5 | 0.08 | 0.12117 | 0.12583 | 0.08919 | 0.08734 | 0.08383 |
| 1.0 | 0.03 | 0.17717 | 0.08864 | 0.07746 | 0.07521 | 0.06822 |
| 1.0 | 0.08 | 0.18336 | 0.11553 | 0.11192 | 0.10754 | 0.10048 |
| 2.0 | 0.03 | 0.22473 | 0.08861 | 0.07738 | 0.07793 | 0.07330 |
| 2.0 | 0.08 | 0.22817 | 0.12306 | 0.11637 | 0.10816 | 0.10726 |

Tabela przedstawia połączony RMSE dla ExtraTrees, trybu przyrostu, horyzontu 200 s i testu IID. W każdej z sześciu konfiguracji panel osiąga najniższy RMSE spośród rozważanych strategii z trzema obserwacjami. Przy sprzężeniu 2 i szumie 0.08 wybrana hybryda zbliża się do panelu (RMSE 0.10816 wobec 0.10726, różnica ok. 0.8%). Przedziały bootstrap na obu nasionach obejmują zero. Do stwierdzenia równoważności potrzebny byłby niezależny test z ustalonym wcześniej marginesem.

Przy sprzężeniu 0.5 i szumie 0.08 sama historia wypada słabiej od uśrednionych powtórzeń, podczas gdy obie hybrydy przewyższają powtórzenia. W całej analizie obejmującej także ridge, oba tryby predykcji, horyzonty 100 i 200 s oraz OOD, ustalona hybryda osiąga mniejszy RMSE od panelu w 14 z 96 warunków, a wybrana hybryda w 11 z 96 warunków. Są to powiązane porównania eksploracyjne bez korekty wielokrotnych testów. Wyniki nominalne dla obu wspólnych nasion odtworzono dokładnie.

Pełne wyniki i porównania dla wspólnego zakresu dynamiki znajdują się w [`hybrid_sensitivity/summary.csv`](../hybrid_sensitivity/summary.csv), [`hybrid_sensitivity/paired_bootstrap.csv`](../hybrid_sensitivity/paired_bootstrap.csv) i [`hybrid_sensitivity/strata_summary.csv`](../hybrid_sensitivity/strata_summary.csv).

## Etap 3 — przewidywanie efektu symulowanej interwencji

W `contrast_experiment.py` od wspólnego stanu w 800 s symulowane są dwie gałęzie z identycznymi parametrami i przyszłym bodźcem. Gałąź kontrolna ma mnożnik v7/v8 równy 1, a gałąź interwencji ma mnożnik wylosowany z przedziału 0.35–1. Przewidywany efekt w 900 i 1000 s to różnica ułamka całkowitej puli MAPK będącego MAPK-PP w kontroli i po interwencji.

`efekt = MAPK-PP(kontrola) - MAPK-PP(interwencja)`

Dodatni efekt oznacza zmniejszenie MAPK-PP po interwencji, ujemny efekt oznacza wzrost. Predykcje ograniczono do przedziału [-1, 1]. Oba wyniki pochodzą z tego samego generatora syntetycznego. Mnożnik szybkości jest hipotetyczny i nie ma interpretacji konkretnej dawki leku.

Względem poprzednich eksperymentów rozszerzono porównanie o strategię `context_only`, która wykorzystuje jedynie znane bodźce i mnożnik interwencji, oraz `strength_linear`, czyli liniowy efekt zależny wyłącznie od siły perturbacji. `zero_effect` przewiduje brak efektu i stanowi punkt odniesienia dla współczynnika `skill`. Z góry ustalono dwie hybrydy po trzy pomiary, z MKK-PP lub MKKK-P w 800 s oraz MAPK-PP w 700 i 800 s. Drugi wariant wybrano na podstawie poprzedniego etapu, przed nowymi losowaniami.

- `direct` przewiduje bezpośrednio różnicę obu gałęzi.
- `scaled` przewiduje efekt na jednostkę siły perturbacji `1 - mnożnik`. W treningu wykorzystuje ważoną stratę z wagami równymi kwadratowi siły perturbacji, co pozwala optymalizować błąd samego efektu. Wynik mnoży następnie przez siłę perturbacji, zapewniając fizycznie uzasadniony efekt dokładnie równy zero przy mnożniku 1.
- `OOD_strength` jest dodatkowym niezależnym testem z mocniejszą hipotetyczną perturbacją (mnożnik 0.1–0.35). `OOD` zachowuje dotychczasowe naprzemienne impulsy bodźca. W treningu znana jest siła interwencji, a wszystkie obserwacje markerów poprzedzają interwencję.

Główne porównanie przyjęto dla ExtraTrees w trybie `scaled`, sprzężenia 1, szumu 0.03, horyzontu 200 s i testu IID. Sprawdzana hipoteza dotyczy przewagi historii nad średnią z powtórzeń, a następnie wartości dodania markera w strategii hybrydowej względem samej historii i panelu. Porównania modeli bezpośrednich, ridge i OOD są analizami dodatkowymi.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python contrast_experiment.py --train 2000 --test 600 --seeds 5 --seed-start 40 --trees 100 --jobs 1 --feedback 1 --noise 0.03 --out contrast_results
python summarize.py contrast_results
```

Oprócz `scores.csv`, `summary.csv` i `paired_bootstrap.csv` zapisano `targets.csv` z rozkładem efektów, `oracle.csv` z wynikiem symulatora wykorzystującego prawdziwy stan, ale nominalne parametry, oraz `zero_condition.csv` z błędem predykcji, gdy mnożnik interwencji zostanie ustawiony na 1. Kontrole numeryczne obejmują porównanie z dotychczasowym symulatorem, zmniejszenie kroku integracji i identyczność gałęzi dla mnożnika 1.

### Wyniki predykcji kontrastu (21 grudnia 2026)

Wykonano pięć nowych powtórzeń (nasiona 40–44) dla sprzężenia 1 i szumu 0.03. Wylosowano 19 000 niezależnych konfiguracji, w tym 10 000 treningowych i po 3000 testowych dla IID, OOD bodźca oraz OOD siły perturbacji. Każdą konfigurację symulowano przez obie gałęzie. Maksymalna różnica efektu przy zmniejszeniu kroku integracji z 2 s do 1 s wyniosła 5.2e-8 ułamka całkowitej puli MAPK, zaś efekt dla identycznych gałęzi wynosił dokładnie zero. Refaktoryzację symulatora sprawdzono względem wcześniejszej implementacji na próbie dla sprzężenia 0.1, 0.5, 1 i 2, uzyskując identyczne wyniki trajektorii.

| Strategia | IID scaled | OOD bodźca scaled | OOD siły scaled | OOD siły direct |
|:---|---:|---:|---:|---:|
| Brak efektu | 0.10018 | 0.09145 | 0.23752 | 0.23752 |
| Siła perturbacji (liniowa) | 0.08081 | 0.07455 | 0.18920 | 0.18920 |
| Kontekst | 0.08129 | 0.07226 | 0.18652 | 0.18943 |
| Uśrednione powtórzenia | 0.05941 | 0.05204 | 0.15181 | 0.16108 |
| Historia MAPK-PP | 0.03982 | 0.04221 | 0.09607 | 0.12058 |
| Hybryda z MKK-PP | 0.03614 | 0.03892 | 0.09236 | 0.11828 |
| Hybryda z MKKK-P | 0.03014 | 0.03340 | 0.08519 | 0.10974 |
| Panel 3 markerów | 0.02876 | 0.03140 | 0.08413 | 0.10968 |
| Pełny stan (5) | 0.02872 | 0.03106 | 0.08463 | 0.11131 |

Tabela przedstawia połączony RMSE dla ExtraTrees i horyzontu 200 s. W głównym porównaniu historia zmniejsza RMSE względem uśrednionych powtórzeń o 33.0%, a hybryda z MKKK-P względem historii o 24.3%. Wszystkie pięć sparowanych 95% przedziałów bootstrap potwierdza kierunek obu różnic. Panel ma RMSE niższy od hybrydy z MKKK-P o 4.6%, a przedziały różnicy MSE obejmują zero w czterech z pięciu nasion. Równoważność wymaga niezależnego testu i wcześniej ustalonego marginesu.

Uwzględnienie zależności efektu od siły perturbacji poprawiło ekstrapolację na `OOD_strength`. RMSE dla panelu spadł z 0.10968 (tryb `direct`) do 0.08413 (tryb `scaled`), czyli o 23.3%, a dla historii o 20.3%. Dodatkowo każdy model skalowany przewiduje dokładnie zerowy efekt w wariancie bez perturbacji. Modele bezpośrednie osiągają w tej kontroli niezerowy średni błąd bezwzględny (np. 0.00383 dla panelu w IID).

Rzeczywisty średni efekt po 200 s w symulatorze wynosi 0.04948 w IID i 0.14542 w `OOD_strength`. Mechanistyczny oracle z prawdziwym stanem i nominalnymi parametrami ma RMSE odpowiednio 0.02719 i 0.05577. Wyniki uczenia dotyczą przewidywania efektów wygenerowanych przez konkretny symulator na podstawie znanego bodźca i hipotetycznej interwencji.

Pełne wyniki znajdują się w [`contrast_results/summary.csv`](../contrast_results/summary.csv), [`contrast_results/paired_bootstrap.csv`](../contrast_results/paired_bootstrap.csv), [`contrast_results/targets.csv`](../contrast_results/targets.csv), [`contrast_results/oracle.csv`](../contrast_results/oracle.csv) i [`contrast_results/zero_condition.csv`](../contrast_results/zero_condition.csv).

![Predykcja efektu perturbacji w testach IID i OOD siły perturbacji](../contrast_results/effect_comparison.png)

### Analiza wrażliwości kontrastu

Na dwóch z pięciu nasion głównych (40 i 41) powtórzono eksperyment dla sprzężenia 0.5, 1 i 2 oraz szumu 0.03 i 0.08. Wyniki nominalne odtworzono dokładnie dla obu wspólnych nasion. Ten etap ponownie wykorzystuje konfiguracje z testu głównego i ma charakter eksploracyjny.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python contrast_experiment.py --train 2000 --test 600 --seeds 2 --seed-start 40 --trees 100 --jobs 1 --feedback 0.5 1 2 --noise 0.03 0.08 --out contrast_sensitivity
python summarize.py contrast_sensitivity
```

| Sprzężenie | Szum | Powtórzenia | Historia | Hybryda MKK-PP | Hybryda MKKK-P | Panel |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 0.03 | 0.03486 | 0.03208 | 0.02682 | 0.02765 | 0.02383 |
| 0.5 | 0.08 | 0.03614 | 0.03406 | 0.03220 | 0.03246 | 0.02928 |
| 1.0 | 0.03 | 0.05997 | 0.04089 | 0.03656 | 0.02911 | 0.02817 |
| 1.0 | 0.08 | 0.06116 | 0.04676 | 0.04839 | 0.03992 | 0.03995 |
| 2.0 | 0.03 | 0.08392 | 0.04346 | 0.03788 | 0.03361 | 0.03090 |
| 2.0 | 0.08 | 0.08477 | 0.05365 | 0.05430 | 0.04440 | 0.04360 |

Tabela przedstawia połączony RMSE dla ExtraTrees, trybu skalowanego, horyzontu 200 s i testu IID. Hybryda z MKKK-P osiąga niższy RMSE od historii we wszystkich sześciu konfiguracjach. Przy sprzężeniu 1 i szumie 0.08 uzyskuje praktycznie taki sam RMSE jak panel (0.03992 wobec 0.03995), a oba przedziały bootstrap obejmują zero. W teście OOD siły perturbacji hybryda uzyskuje niższy połączony RMSE od panelu przy sprzężeniu 1 i szumie 0.08 oraz przy sprzężeniu 2 dla obu wartości szumu. To przesłanki do sformułowania przyszłej hipotezy o równoważności przy mniejszej liczbie rodzajów markerów.

Pliki [`contrast_sensitivity/summary.csv`](../contrast_sensitivity/summary.csv) i [`contrast_sensitivity/paired_bootstrap.csv`](../contrast_sensitivity/paired_bootstrap.csv) zawierają pełne wyniki. Rozkłady efektów w [`contrast_sensitivity/targets.csv`](../contrast_sensitivity/targets.csv) pokazują, że we wszystkich wykonanych konfiguracjach testowych interwencja zmniejszała lub pozostawiała bez zmian udział MAPK-PP względem kontroli.

## Etap 4 — niezależny model Huang–Ferrell

Model Huang–Ferrell (1996) opisuje 22 dynamiczne postaci molekularne, w tym kompleksy kinaz z substratami i fosfatazami. W pliku źródłowym SBML występuje 20 reakcji (10 reakcji wiązania odwracalnego i 10 reakcji katalitycznych). Jest to niezależna implementacja kaskady MAPK z jawnymi kompleksami i kinetyką masowego działania. Nie zawiera jawnej pętli ujemnego sprzężenia MAPK-PP na aktywację MKKK występującej w modelu Kholodenko. [BioModels BIOMD0000000009](https://github.com/biomodels/BIOMD0000000009), [Huang i Ferrell, 1996](https://doi.org/10.1073/pnas.93.19.10078).

Oryginalny plik SBML i jego licencja CC0 znajdują się w [`models/huang_ferrell/`](../models/huang_ferrell/). Plik pobrano z przypiętego commitu [`fbe0a919778acd9f5a47602dd82de3ea1e0bffa9`](https://github.com/biomodels/BIOMD0000000009/tree/fbe0a919778acd9f5a47602dd82de3ea1e0bffa9), SHA256 `9ba9698e8644b6504c296853cbbe642bb3c22042be528361c1fd24a57fe47c1d`.

### Walidacja implementacji

`huang_ferrell.py` symuluje źródłowy SBML przez libRoadRunner 2.10.0 (CVODE). Dla kontroli numerycznej niezależnie odczytuje stechiometrię i równania MathML i całkuje nominalny model metodą BDF z SciPy. Sprawdzane są wszystkie 22 stężenia i trzy źródłowe reguły normalizacji na siatce 0–150 s. Kontrola dodatkowo porównuje trajektorię przed i po promocji lokalnych parametrów SBML do parametrów globalnych, co pozwala zmieniać je w czasie. Maksymalna różnica między niezależnymi integratorami wyniosła 8.4e-10 w jednostkach stężenia źródłowego i 7.0e-10 dla znormalizowanych markerów. Bilans wszystkich siedmiu pul sprawdzono analitycznie z macierzy stechiometrii oraz numerycznie dla symulowanych trajektorii.

Dodatkowo odtworzono pełny zmodyfikowany protokół z losowymi parametrami, zmiennymi bodźcami i obiema gałęziami interwencji niezależnie w SciPy. Maksymalne różnice względem RoadRunner wyniosły 5.1e-8 dla prognozowanych stanów i 7.3e-9 dla kontrastu. Kontrolę dodano do kodu i zapisano oddzielnie w [`modified_protocol_validation.json`](../huang_results/modified_protocol_validation.json).

### Protokół syntetyczny

- Pięć odpowiedników obserwacji z wcześniejszego benchmarku to ułamki całkowitych, zachowanych pul fosforylowanych kinaz, uwzględniające zarówno wolne formy, jak i odpowiednie kompleksy. Dla MKKK uwzględnia się również kompleksy z aktywatorem i fosfatazą, dzięki czemu mianownik benchmarku jest zachowany. Kolumna `five_markers` oznacza pięć takich zagregowanych pomiarów. Pełny stan mechanistyczny składa się z 22 postaci.
- Rozkłady losowych początkowych frakcji fosforylacji, pięciu bodźców i mnożnika perturbacji zaczerpnięto z wcześniejszego benchmarku. Początkowe kompleksy są zerowe, a całkowite pule zachowują nominalne wartości SBML. Dziesięć niezależnych mnożników lognormalnych skaluje po trzy stałe szybkości (wiązanie, dysocjację i katalizę) każdego z dziesięciu cykli. Bodziec modyfikuje katalizę aktywacji MKKK (`r1b_k2`), a hipotetyczna interwencja katalizę pierwszej i drugiej fosforylacji MAPK (`r7b_k7`, `r9b_k9`). Wszystkie te modyfikacje są założeniami eksperymentu syntetycznego.
- Skalę czasu ustalono przed właściwym testem. Na 256 odrębnych konfiguracjach kalibracyjnych (nasiono 49) porównano czasy interwencji 1, 2, 4, 8, 12 i 24 s, zachowując proporcje wcześniejszego schematu. Kryterium była maksymalna mediana rozstępu MAPK-PP w trzech pomiarach przed interwencją. Wybrano 8 s, więc historia obejmuje 6, 7 i 8 s, a cele 9 i 10 s. Przy 24 s model jest w znacznej części bliski nasycenia. Kalibracja nie dopasowuje modeli ML i nie wykorzystuje trajektorii testowych.
- W głównym teście szum 0.03 odpowiada wcześniejszym eksperymentom. Dodatkowy wariant bez szumu pozwala oszacować rolę jakości pomiaru. Główny model prognozy stanu to ExtraTrees w trybie przyrostu, a model kontrastu to ExtraTrees w trybie skalowanym, w obu przypadkach dla IID i horyzontu 2 s. Warianty bezpośrednie, ridge, OOD bodźca i OOD siły perturbacji są analizami dodatkowymi.
- `hybrid3` wykorzystuje MAPK-PP w 7 i 8 s oraz MKK-PP w 8 s. `hybrid_recent_mkkkp` wykorzystuje w tych samych chwilach MKKK-P jako dodatkowy marker. Opcjonalny wybór hybrydy na walidacji treningowej obejmuje odstępy 1 i 2 s. Dwa wcześniejsze eksperymenty dotyczyły wyłącznie modelu Kholodenko, więc w plikach dla Huang–Ferrell pole `feedback=0.0` służy zgodności formatu i nie jest wynikiem skanowania tego samego parametru sprzężenia.

```bash
python -m pip install -r requirements-huang.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python huang_experiment.py --train 2000 --test 600 --seeds 5 --seed-start 50 --trees 100 --jobs 1 --observation-time 8 --noise 0.03 0 --out huang_results
python summarize.py huang_results/response
python summarize.py huang_results/contrast
```

Wyniki prognozy stanu i kontrastu trafiają do osobnych podkatalogów, a `source_validation.csv` i `timing_calibration.csv` zawierają odpowiednio porównanie integratorów i kalibrację czasu. `run.json` przechowuje metadane solvera, hash źródła, czasy obserwacji i maksymalne błędy zachowania masy dla każdego nasiona. Dla każdego testu wyznaczono ponadto oracle mechanistyczny z prawdziwym stanem 22 postaci, ale nominalnymi parametrami. Wznowienie korzysta z zapisanego kompletu wyników ukończonego nasiona.

![Kontrola trajektorii źródłowej i kalibracja czasu](../huang_results/source_validation.png)

### Wyniki niezależnego benchmarku (23 grudnia 2026)

Ukończono pięć nasion (50–54) z 19 000 nowymi konfiguracjami, w tym 10 000 treningowych i po 3000 testowych IID, OOD bodźca i OOD siły perturbacji. Każda konfiguracja została zasymulowana w obu gałęziach i ponownie wykorzystana dla dwóch poziomów szumu. Maksymalny względny błąd zachowania masy w całym eksperymencie wyniósł 2.85e-6 i mieści się w ustalonym progu 1e-5. Efekt wariantu identycznego z kontrolą wynosi dokładnie zero.

Wyniki ExtraTrees dla IID i horyzontu 2 s. W prognozie stanu wykorzystano tryb przyrostu, a w prognozie kontrastu tryb skalowany.

| Strategia | Stan, szum 0.03 | Stan, bez szumu | Kontrast, szum 0.03 | Kontrast, bez szumu |
|:---|---:|---:|---:|---:|
| Uśrednione powtórzenia | 0.04233 | 0.03067 | 0.03287 | 0.02845 |
| Historia MAPK-PP | 0.04323 | 0.02860 | 0.03205 | 0.02723 |
| Hybryda z MKK-PP | 0.04214 | 0.02552 | 0.02921 | 0.02250 |
| Hybryda z MKKK-P | 0.04239 | 0.02495 | 0.03057 | 0.02433 |
| Panel trzech markerów | 0.04538 | 0.02398 | 0.03088 | 0.02209 |
| Pięć markerów | 0.04259 | 0.02378 | 0.03030 | 0.02200 |

- Przy szumie 0.03 prognoza stanu z samej historii ma RMSE większy o 2.1% względem uśrednionych powtórzeń. Dla kontrastu historia obniża RMSE o 2.5%, z mieszanym kierunkiem sparowanych różnic na poszczególnych nasionach. W modelu Kholodenko analogiczne redukcje wynosiły odpowiednio 50.3% i 33.0%. Korzyść z historii jest więc zależna od warunków dynamiki i pomiaru.
- Przy szumie 0.03 hybryda z MKK-PP uzyskała niższy RMSE od panelu o 7.1% dla stanu i o 5.4% dla kontrastu. Kierunek różnicy MSE jest zgodny na wszystkich pięciu nasionach, a 95% przedziały bootstrap są całkowicie powyżej zera odpowiednio dla trzech i dwóch z nich. Dla programu badawczego jest to przesłanka do ponownego zbadania doboru dodatkowego markera.
- Przy wyłączeniu szumu historia poprawiła RMSE względem uśrednionych powtórzeń o 6.8% dla stanu i o 4.3% dla kontrastu. Panel uzyskał najniższy RMSE spośród ustalonych strategii z trzema pomiarami w obu celach. To dodatkowa analiza na tych samych trajektoriach.
- W OOD siły perturbacji model skalowany zmniejsza RMSE panelu z 0.30707 do 0.25580 (16.7%). Błąd pozostaje duży względem mechanistycznego oracle z prawdziwym stanem (0.06576), a różnice pomiędzy strategiami markerów są niewielkie. Sama wiedza o kontekście daje RMSE 0.25655. Skalowanie zapewnia warunek zerowego efektu i częściowo poprawia ekstrapolację, ale jego skuteczność zmienia się między generatorami.

### Rola zakresu dynamiki

Mediana rozstępu MAPK-PP w kalibracji Huang–Ferrell wyniosła 0.01245 dla wybranego okna, przy szumie 0.03. W teście prognozy stanu przy tym szumie historia wypada korzystniej jedynie w najwyższym tercylu dynamiki przed interwencją. Tercyle są wyznaczone na treningu.

| Tercyl rozstępu | n | Uśrednione powtórzenia | Historia | Hybryda MKK-PP | Panel |
|:---|---:|---:|---:|---:|---:|
| Niski | 1026 | 0.03367 | 0.03793 | 0.03601 | 0.03852 |
| Średni | 951 | 0.03609 | 0.03830 | 0.03780 | 0.04119 |
| Wysoki | 1023 | 0.05391 | 0.05171 | 0.05078 | 0.05452 |

Powyższe RMSE to oszacowania punktowe dla dodatkowej analizy retrospektywnej. W najwyższym tercylu historia redukuje RMSE względem powtórzeń o 4.1%. Progi treningowe w Huang–Ferrell wynoszą około 0.007 i 0.018, podczas gdy w nominalnym Kholodenko około 0.19 i 0.27. Różnice topologii, rozkładu stanów, skal czasu i amplitudy zmian występują łącznie, więc samo porównanie dwóch generatorów nie pozwala izolować mechanizmu odpowiedzialnego za wynik.

Porównanie względnego RMSE wykonano dla głównych scenariuszy obu modeli przy ich własnych horyzontach i identycznym budżecie trzech skalarnych pomiarów. Dane znajdują się w [`cross_model_summary.csv`](../huang_results/cross_model_summary.csv).

![Względna dokładność pomiarów w dwóch modelach MAPK](../huang_results/cross_model_comparison.png)

Wyniki szczegółowe są dostępne w [`huang_results/response/summary.csv`](../huang_results/response/summary.csv), [`huang_results/contrast/summary.csv`](../huang_results/contrast/summary.csv), [`huang_results/response/strata_summary.csv`](../huang_results/response/strata_summary.csv) i plikach `paired_bootstrap.csv` w obu podkatalogach.

## Etap 5 — dobór pomiarów zależnie od dynamiki i szumu

Hipoteza robocza zakłada, że użyteczność historii względem powtórzeń technicznych rośnie wraz z zakresem zmian rzeczywistego MAPK-PP w relacji do błędu pomiaru. Sprawdzamy ją dla dwóch modeli w porównywalnych przedziałach dynamiki i przy trzech poziomach szumu. Test obejmuje prognozę stanu (ExtraTrees, tryb przyrostu) i kontrast symulowanej interwencji (ExtraTrees, tryb skalowany) w dłuższym z dwóch względnych horyzontów.

### Kalibracja i dopasowanie zakresu dynamiki

Przed właściwym losowaniem ustalono trzy przedziały rozstępu MAPK-PP przed interwencją: poniżej 0.03, od 0.03 do 0.10 i od 0.10 do 0.30. W każdym generatorze na osobnej, 128-elementowej próbie (nasiono 59) oceniono 15 kombinacji czasu interwencji i mnożnika początkowych frakcji fosforylacji. Kandydatów wybrano przez maksymalizację sumy liczebności w przypisanych przedziałach z wymogiem odrębnego protokołu dla każdego z trzech przedziałów. Obserwacje w 75%, 87.5% i 100% czasu przed interwencją oraz horyzonty 12.5% i 25% zachowują proporcję poprzednich eksperymentów. Początkowa defosforylacja przenosi brakującą masę do odpowiednich form nieufosforylowanych.

Do właściwego testu każdy z trzech przypisanych protokołów dostarcza po 600 trajektorii treningowych i 200 testowych na nasiono. Rosnący zakres dynamiki jest celem protokołu i nie jest gwarantowany dla pojedynczej trajektorii. Dlatego dodatkowo wyznaczono rzeczywisty, bezszumowy rozstęp dla każdej trajektorii testowej i przeprowadzono retrospektywną analizę według ustalonych przedziałów. Przypisany protokół, czas i początkowy mnożnik są znane modelowi. Prawdziwy rozstęp służy wyłącznie do analizy końcowej.

W analizie standaryzowanej (`matched`) używane są z góry ustalone drobniejsze przedziały [0, 0.01, 0.03, 0.06, 0.10, 0.20, 0.30]. Wagi wyznacza minimum liczebności dwóch generatorów w każdym przedziale na połączonych próbach kalibracyjnych wybranych protokołów (pomija się przedziały z minimum poniżej ośmiu). Wagi są normalizowane do jedności i wspólne dla obu modeli. Jeżeli w danym nasionie zabraknie trajektorii w którymś wspólnym przedziale, wynik standaryzowany dla tego nasiona pozostaje niedostępny. Standaryzacja dopasowuje histogram rozstępu w przybliżeniu i nie usuwa innych różnic pomiędzy generatorami.

Wybrane protokoły i ich mediany w niezależnej kalibracji.

| Generator | Przypisany reżim | Czas interwencji (s) | Skala początkowej fosforylacji | Mediana rozstępu |
|:---|:---|---:|---:|---:|
| Kholodenko | Niski | 640 | 0 | 0.00092 |
| Kholodenko | Średni | 80 | 1 | 0.05818 |
| Kholodenko | Wysoki | 160 | 0 | 0.25742 |
| Huang–Ferrell | Niski | 4 | 0 | 0.00000084 |
| Huang–Ferrell | Średni | 32 | 0.25 | 0.04762 |
| Huang–Ferrell | Wysoki | 16 | 0.25 | 0.20660 |

W kalibracji oba generatory mają dostateczny wspólny zakres we wszystkich sześciu drobniejszych przedziałach. Wagi standaryzacji wynoszą kolejno 0.4156, 0.0714, 0.1104, 0.1169, 0.1753 i 0.1104.

### Wybór schematu przed wykonaniem pomiaru

Porównujemy pięć ustalonych schematów z trzema obserwacjami: uśrednione powtórzenia, historię MAPK-PP, hybrydę z MKK-PP, hybrydę z MKKK-P i panel. Na 20% treningu wydzielonym osobno w każdym przypisanym protokole dopasowuje się dwie reguły wyboru. `fixed_selected` wybiera jeden globalnie najlepszy schemat, a `adaptive` wybiera najlepszy schemat osobno dla każdego znanego protokołu, celu i poziomu szumu. Następnie modele predykcyjne są ponownie dopasowywane do całego treningu i oceniane na nowych trajektoriach. Reguła adaptacyjna zna przypisany protokół i szum przed pomiarem. Nie zużywa dodatkowego pomiaru ani nie wykorzystuje rzeczywistego rozstępu trajektorii testowej.

Główne porównanie to sparowane różnice MSE między historią a średnią z powtórzeń w obu generatorach przy szumie 0.03 w trzech przedziałach rzeczywistej dynamiki. Szumy 0.01 i 0.08, standaryzowane porównania oraz reguła adaptacyjna stanowią dodatkowe analizy. Przedziały bootstrap są warunkowe względem dopasowanych modeli. Wariant standaryzowany stosuje resampling wewnątrz drobnych przedziałów i stałe wagi z kalibracji.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python dynamics_experiment.py --train-per-regime 600 --test-per-regime 200 --seeds 3 --seed-start 60 --trees 80 --jobs 1 --noise 0.01 0.03 0.08 --out dynamics_results
```

`calibration.csv` i `calibration.json` zapisują wybór protokołów, liczebności i wagi wspólnego histogramu. `scores.csv`, `summary.csv` i `paired_bootstrap.csv` zawierają wyniki ogólne, przedziałowe i standaryzowane. `policy.csv` dokumentuje wybór schematu wyłącznie na walidacji treningowej, a `band_diagnostics.csv` rzeczywiste rozkłady dynamiki i zakresy celów w testach. Współczynnik `skill` na tym etapie jest liczony względem uśrednionych powtórzeń. W `summary.csv` `relative_to_repeat` to stosunek RMSE do RMSE powtórzeń, więc wartość poniżej 1 oznacza zmniejszenie błędu. Test dotyczy syntetycznego losowania IID w wybranych protokołach, z osobnymi modelami ML dla każdego generatora i poziomu szumu.

### Wyniki dopasowanego benchmarku (23 grudnia 2026)

Wykonano trzy nowe nasiona (60–62) w obu generatorach, łącznie 14 400 konfiguracji, w tym 10 800 treningowych i 3600 testowych. Program ponownie wykorzystuje te same trajektorie dla wszystkich poziomów szumu. Wszystkie sześć drobnych przedziałów wspólnego zakresu występowało w każdym nasionie testowym. W modelu Huang–Ferrell maksymalny względny błąd zachowania masy wyniósł 2.71e-6. Kontrole zmniejszenia kroku lub tolerancji oraz gałęzi kontrolnej przeszły. Uogólniony protokół Kholodenko odtworzył także bitowo dotychczasowe wyniki symulacji dla czasu interwencji 800 s na próbie kontrolnej.

Poniższa tabela przedstawia procentową redukcję RMSE historii względem uśrednionych powtórzeń przy wspólnych wagach przedziałów dynamiki. Wartość ujemna oznacza większy błąd historii.

| Generator i cel | Szum 0.01 | Szum 0.03 | Szum 0.08 |
|:---|---:|---:|---:|
| Kholodenko, stan | -3.2% | -17.1% | -25.1% |
| Kholodenko, kontrast | +16.7% | +4.2% | -6.2% |
| Huang–Ferrell, stan | +8.5% | -7.1% | -20.8% |
| Huang–Ferrell, kontrast | -0.3% | -7.0% | -5.4% |

Szum zmienia użyteczność historii, ale prosty wzrost korzyści wraz z rozstępem dynamiki nie wystąpił w sposób konsekwentny. Przy szumie 0.03 historia w modelu Kholodenko pogorszyła prognozę stanu w niskim, średnim i wysokim przedziale, odpowiednio o 6.7%, 27.6% i 31.2%. Dla kontrastu w tym samym modelu korzyść wyniosła 4.4% i 8.2% w pierwszych dwóch przedziałach, po czym błąd wzrósł o 1.9% w najwyższym. W Huang–Ferrell przy szumie 0.03 historia pogorszyła prognozę stanu we wszystkich trzech przedziałach, a kontrast poprawiła o 7.2% tylko w niskim przedziale. Główny kontrast Kholodenko w dopasowanej prognozie stanu miał ujemny `mse_gain` i 95% przedział w całości poniżej zera na wszystkich trzech nasionach. Dla dopasowanego kontrastu interwencji Kholodenko przedziały wskazały przewagę historii na dwóch z trzech nasion. Są to warunkowe przedziały, bez korekty wielokrotnych porównań.

![Wpływ szumu i rozstępu na użyteczność historii](../dynamics_results/history_noise_dynamics.png)

### Wynik reguły adaptacyjnej

Przy szumie 0.03 reguła wybierająca schemat osobno dla znanego protokołu zmniejszyła RMSE względem schematu wybranego globalnie na tej samej walidacji treningowej.

| Generator i cel | RMSE schematu globalnego | RMSE reguły adaptacyjnej | Redukcja RMSE w całym teście | Redukcja w dopasowanym zakresie |
|:---|---:|---:|---:|---:|
| Kholodenko, stan | 0.03312 | 0.02845 | 14.1% | 12.0% |
| Kholodenko, kontrast | 0.00864 | 0.00767 | 11.2% | 3.7% |
| Huang–Ferrell, stan | 0.03372 | 0.03372 | 0.0% | 0.0% |
| Huang–Ferrell, kontrast | 0.02633 | 0.02635 | -0.1% | -0.1% |

Dla prognozy stanu w Kholodenko wszystkie trzy sparowane przedziały bootstrap w całym teście są powyżej zera. Dla kontrastu jeden przedział jest powyżej zera, a dwa obejmują zero. Przy wysokim szumie 0.08 redukcja RMSE kontrastu w dopasowanym zakresie Kholodenko wyniosła 17.4%. W Huang–Ferrell przy szumie 0.03 reguła adaptacyjna dla prognozy stanu wybierała uśrednione powtórzenia w każdym protokole. Dla kontrastu wyniki obu reguł są zbliżone. Reguła adaptacyjna używa wyłącznie przypisanego protokołu i znanego poziomu szumu, a każda wybrana strategia ma trzy skalarne obserwacje.

![Porównanie wyboru schematu globalnego i adaptacyjnego](../dynamics_results/adaptive_policy.png)

Wyniki są dostępne w [`dynamics_results/summary.csv`](../dynamics_results/summary.csv), [`dynamics_results/paired_bootstrap.csv`](../dynamics_results/paired_bootstrap.csv) i [`dynamics_results/policy.csv`](../dynamics_results/policy.csv).

## Etap 6 — ukryty stan szlaku i sekwencyjny wybór pomiarów

Testujemy dwie hipotezy. Pierwsza dotyczy tego, czy historia pomaga odtworzyć aktywność wcześniejszych kinaz przy znanej bieżącej wartości MAPK-PP. Druga dotyczy tego, czy pojedynczy wczesny pomiar pozwala poprawić decyzję o dwóch następnych pomiarach. Używamy sześciu protokołów ustalonych w etapie 5, nowych nasion 70–72, szumów 0.01 i 0.03 oraz dłuższego horyzontu dla prognozy stanu i kontrastu. Główna ocena sekwencyjnego wyboru dotyczy szumu 0.03.

### Diagnostyka ukrytego stanu

Na symulowanych trajektoriach przewidujemy prawdziwe ułamki MKKK-P i MKK-PP w czasie interwencji. Kolejno do znanego kontekstu i bieżącego bezszumowego MAPK-PP (`current`) dodajemy różnicę między ostatnimi dwoma pomiarami (`current_slope`) oraz drugą różnicę skończoną, równą różnicy dwóch kolejnych przyrostów (`history`). Podajemy RMSE osobno dla obu markerów i wspólny RMSE z ich połączonych błędów kwadratowych.

Na wydzielonych 20% trajektorii treningowych szacujemy kwadrat błędu rekonstrukcji obu markerów przez model bieżącego MAPK-PP dopasowany na pierwszych 80%. Osobny model przewiduje ten błąd z kontekstu i bieżącego bezszumowego MAPK-PP. Tercyle jego predykcji, wyznaczone na walidacji osobno w każdym protokole, wyznaczają trzy poziomy operacyjnie rozumianej niejednoznaczności stanu. W teście sprawdzamy, czy rekonstrukcja rzeczywiście staje się trudniejsza w wyższych tercylach i czy wzrasta korzyść z historii dla prognozy. Ocena używa prawdziwego MAPK-PP, więc tercyle służą wyłącznie diagnostyce symulatora. Dla ostatniej hipotezy podajemy także sparowaną różnicę zysków MSE między najwyższym a najniższym tercylem, z bootstrapem wewnątrz tercyli.

### Reguła wyboru po pierwszym pomiarze

Wspólny pierwszy pomiar dotyczy MAPK-PP w 75% czasu do interwencji. Dalsze dwie obserwacje mogą obejmować:

- MAPK-PP w 87.5% i 100% czasu (`history3`).
- Dwa niezależne pomiary MAPK-PP w 100% czasu, uśredniane przez model (`early_repeat2`).
- MAPK-PP i MKK-PP w 100% czasu (`early_mkkpp`).
- MAPK-PP i MKKK-P w 100% czasu (`early_mkkkp`).

Reguła `sequential` na podstawie znanego protokołu i szumu sprawdza, czy pierwszy zaobserwowany wynik jest powyżej mediany z części dopasowującej modeli. Najlepszy wariant w każdej gałęzi wybiera wyłącznie na walidacji. Jeżeli gałąź ma mniej niż 20 trajektorii walidacyjnych, korzysta z wariantu wybranego dla całego protokołu. `protocol_early` wybiera na walidacji wariant z tego samego zestawu i również zużywa wspólny pierwszy pomiar. `protocol_free` odtwarza wybór z etapu 5 na nowych trajektoriach i może przeznaczyć wszystkie trzy obserwacje na końcowe powtórzenia lub panel. Wszystkie schematy dysponują trzema obserwacjami. Reguła sekwencyjna podejmuje decyzję przed pozostałymi dwoma pomiarami. Prawdziwy stan, szacowana niejednoznaczność i przyszły wynik służą do oceny, a nie do decyzji testowej.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python sequential_experiment.py --out sequential_results
```

`summary.csv` i `paired_bootstrap.csv` zawierają wyniki sekwencji i porównań z regułami zależnymi od protokołu. `policy.csv` zapisuje progi, walidacyjne MSE i liczbę testowych wyborów. `hidden_summary.csv`, `hidden_paired.csv`, `ambiguity.csv` oraz `ambiguity_interaction.csv` obejmują rekonstrukcję stanu i analizę warunkową. Przedziały bootstrap są liczone osobno dla nasion, warunkowo względem dopasowanych modeli, bez korekty wielokrotnych porównań.

### Wyniki etapu 6 (25 grudnia 2026)

Uruchomiono wszystkie trzy nasiona w obu generatorach. Dodanie dwóch wcześniejszych, bezszumowych wartości MAPK-PP obniżyło wspólny RMSE rekonstrukcji MKKK-P i MKK-PP z 0.09599 do 0.05123 w Kholodenko (46.6%) i z 0.04509 do 0.02899 w Huang–Ferrell (35.7%). Sparowane przedziały 95% dla zysku MSE były dodatnie na wszystkich nasionach. W Huang–Ferrell poprawa dotyczyła głównie MKK-PP. [RMSE rekonstrukcji](../sequential_results/hidden_summary.csv), [przedziały](../sequential_results/hidden_paired.csv).

Przy szumie 0.03 reguła sekwencyjna nie zmniejszyła połączonego RMSE względem `protocol_early` w żadnej z czterech kombinacji generatora i celu. Wzrost RMSE wyniósł 0.6% i 3.9% dla Kholodenko oraz 0.5% i 0.5% dla Huang–Ferrell, odpowiednio dla stanu i kontrastu. W prognozie stanu Kholodenko błąd był także o 11.5% wyższy od `protocol_free`. Wszystkie przedziały różnicy korzyści historii między wysoką a niską niejednoznacznością przy szumie 0.03 obejmowały zero dla porównania z `early_repeat2`. Stopień niejednoznaczności jest tu przybliżony błędem modelu rekonstrukcji. [Wyniki predykcji](../sequential_results/summary.csv), [porównania sparowane](../sequential_results/paired_bootstrap.csv), [różnice między tercylami](../sequential_results/ambiguity_interaction.csv).
