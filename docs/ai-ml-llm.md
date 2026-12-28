# AI/ML i LLM Engineering w projekcie MAPK

Asystent ułatwia porównywanie wariantów zapisanych w czterech tabelach wynikowych. Czytelnik może zapytać o konkretny cel, model i poziom szumu, otrzymać wyliczone RMSE i sprawdzić wartości w cytowanych wierszach CSV.

## Zastosowane kompetencje

| Obszar | Implementacja | Weryfikacja |
|---|---|---|
| Modelowanie danych i feature engineering | Symulatory ODE generują sparowane trajektorie. Te same obserwacje przed perturbacją są współdzielone przez historię, panel i powtórzenia techniczne. | Testy integracji, bilanse masy, zerowy efekt w identycznych gałęziach. [Symulator](../experiment.py), [model SBML](../huang_ferrell.py) |
| Uczenie nadzorowane | Ridge i ExtraTrees przewidują przyszłą aktywność albo efekt perturbacji. Modele wykorzystują kontekst bodźców i cechy odpowiadające wybranemu budżetowi pomiarów. | Porównanie z punktami odniesienia, odrębne testy IID i OOD, RMSE i bootstrap sparowany. [Eksperyment](../contrast_experiment.py) |
| Polityki wyboru i walidacja | Trening służy do dopasowania predyktorów i wyboru pomiarów na wydzielonej walidacji. Reguła sekwencyjna podejmuje decyzję po pierwszej obserwacji. | Nowe nasiona testowe, porównanie reguł przy tym samym budżecie trzech pomiarów. [Kod](../sequential_experiment.py), [wyniki](../sequential_results/summary.csv) |
| Function calling i odpowiedzi oparte na danych | OpenAI Responses API zwraca jedno wywołanie `compare_mapk_results` ze ścisłym schematem. Kod wykonuje dokładne wyszukiwanie i oblicza redukcję RMSE po stronie aplikacji. | Kontrola kombinacji filtrów, obsługa braku danych, wskazanie pliku i numeru wiersza, test klienta z transportem HTTP w pamięci. [Asystent](../results_assistant.py), [testy](../tests/test_results_assistant.py) |
| Ewaluacja LLM | Dziewięć przypadków po polsku i angielsku z referencyjnym planem porównania, wartościami RMSE i oczekiwanym rozpoznaniem pytań spoza zakresu. | Walidacja referencji offline i oddzielny pomiar routingu wybranego modelu. [Przypadki](../evaluation/results_questions.json) |

## Przepływ danych

```mermaid
flowchart LR
    Q[Pytanie] --> L[LLM wybiera filtry]
    P[Dokładne filtry CLI] --> V[Walidacja zapytania]
    L --> V
    V --> R[Odczyt wierszy CSV]
    R --> A[RMSE, różnica i źródła]
```

Do API trafia pytanie i katalog dostępnych filtrów. Wartości RMSE są odczytywane lokalnie z wybranych tabel po zatwierdzeniu planu. Model nie tworzy liczb ani cytatów. Nie otrzymuje narzędzi do zapisu, wykonania kodu lub otwierania dowolnego pliku. Zgodność z JSON Schema pomaga ustalić format, a walidator aplikacji dodatkowo wymaga istnienia obu wierszy w tej samej kombinacji filtrów. Wyjściem jest porównanie punktowych RMSE, bez oceny istotności statystycznej.

## Uruchomienie offline

Polecenia korzystają z biblioteki standardowej Pythona i plików wynikowych z repozytorium.

```bash
python results_assistant.py catalog
python results_assistant.py compare --dataset adaptive --generator Kholodenko \
  --objective response --noise 0.03 --scope overall \
  --reference fixed_selected --alternative adaptive
python results_assistant.py eval
python -m unittest discover -s tests -v
```

`compare --json` wypisuje wartości, filtry i identyfikatory źródeł do automatycznego przetwarzania. Dodatnia redukcja oznacza mniejszy RMSE wariantu alternatywnego. `eval` bez modelu weryfikuje zestaw referencyjny względem zapisanych CSV. Ten wynik mierzy poprawność danych i obliczeń.

## Pytania w języku naturalnym

Zainstaluj opcjonalny SDK, skonfiguruj `OPENAI_API_KEY` w środowisku i podstaw identyfikator swojego modelu obsługującego function calling ze ścisłym schematem. Polecenia `ask` i `eval --model` wysyłają zapytania do API i mogą generować koszty. [Przewodnik API](https://developers.openai.com/api/docs/quickstart), [Function calling](https://developers.openai.com/api/docs/guides/function-calling).

```bash
python -m pip install -r requirements-llm.txt
export MAPK_LLM_MODEL='wstaw_id_modelu'
python results_assistant.py ask --model "$MAPK_LLM_MODEL" \
  'W etapie 5 porównaj adaptacyjny wybór ze schematem globalnym dla stanu w Kholodenko, szum 0,03, cały test.'
python results_assistant.py eval --model "$MAPK_LLM_MODEL"
```

Ewaluacja z modelem sprawdza dokładną zgodność wybranych strategii i filtrów, poprawne rozpoznanie pytań bez odpowiedzi oraz zgodność wartości RMSE po odczycie źródeł. Przypadki obejmują oba modele MAPK, różne cele predykcji, nieobecny poziom szumu i pytanie o dawkę leku. Jest to mały zestaw regresyjny. Test transportu HTTP uruchamia się z SDK i działa bez sieci oraz klucza API.
