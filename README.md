# Analiza e largimit të klientëve në telekomunikacion përmes klasifikimit dhe grupimit

Projekt për lëndën **Analiza e të dhënave**, Universiteti i Prishtinës. Nga nëntë muaj përdorim të shërbimeve telefonike, vlerësojmë nëse klienti do të jetë larguar në fund të muajit 12.

## Riprodhimi

Nga dosja e projektit, me Python 3.14 (testuar me 3.14.3), ekzekutoni komandat e mëposhtme. CSV-ja origjinale përfshihet në dosje. Pas instalimit, analiza funksionon edhe pa internet.

```sh
python -m pip install -r requirements.txt
python analiza_churn.py
```

Në fund të analizës, skripti shfaq dy figurat e raportit dhe i ruan si [ankesat.png](rezultate/ankesat.png) dhe [klasifikimi.png](rezultate/klasifikimi.png). Në PyCharm, figurat shfaqen te **Plots** ose në dritare të veçanta. Për t’i ruajtur pa hapur dritare, përdorni `python analiza_churn.py --no-show`.

| Pyetja | Ku gjendet përgjigjja |
| --- | --- |
| Cilat fusha u përdorën dhe sa klientë u larguan? | [Profili i kolonave](rezultate/profili.csv), [largimet sipas ankesave](rezultate/ankesat.csv) dhe [përmbledhja](rezultate/permbledhje.csv) |
| Si u zgjodh numri i grupeve dhe si u krahasuan me Churn? | [Krahasimi për k = 2–10](rezultate/zgjedhja_k.csv) dhe [grupet me klasat reale](rezultate/grupet.csv) |
| Cili model fitoi dhe si u vlerësua? | [Pesë ndarjet për secilin klasifikues](rezultate/validimi.csv), [testi dhe matricat e konfuzionit](rezultate/testi.csv), [gjashtë kombinimet e hiperparametrave](rezultate/tuning.csv) |

## Burimi i të dhënave

*Iranian Churn* (2020), UCI Machine Learning Repository. Skedari `Customer Churn.csv` shpërndahet siç është marrë nga UCI. Normalizimi i emrave të kolonave dhe përzgjedhja e veçorive bëhen në memorie. [Burimi dhe citimi](https://doi.org/10.24432/C5JW3Z) · [Licenca CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Struktura e projektit

- `analiza_churn.py` – kodi kryesor i analizës.
- `Customer Churn.csv` – dataset-i origjinal.
- `requirements.txt` – bibliotekat e nevojshme për ekzekutim.
- `rezultate/` – rezultatet e analizës në format CSV dhe figurat e gjeneruara.

## Rezultatet

Dosja `rezultate/` përmban rezultatet e klasifikimit, grupimit, validimit dhe testimit të modeleve, si dhe figurat përkatëse të analizës.

Të gjitha rezultatet gjenerohen nga skripti `analiza_churn.py`.

