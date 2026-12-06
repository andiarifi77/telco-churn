# Analiza e largimit të klientëve në telekomunikacion përmes klasifikimit dhe grupimit

Projekt për lëndën **Analiza e të dhënave**, Universiteti i Prishtinës. Nga nëntë muaj përdorim të shërbimeve telefonike, vlerësojmë nëse klienti do të jetë larguar në fund të muajit 12. Punimi sipas formatit të lëndës gjendet te [P2_AndiArifi_FerideUka.docx](P2_AndiArifi_FerideUka.docx).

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

## Rezultatet për mbrojtjen individuale

- **Çfarë parashikohet?** Churn = 1 do të thotë se klienti u largua. Në skedar ka 495 largime nga 3 150 klientë. Fusha Status matet gjatë nëntë muajve të parë, përpara rezultatit.
- **Si mbrohet testi?** Nga 11 parashikuesit dalin 2 836 profile të dallueshme. Profilet identike qëndrojnë në të njëjtën pjesë në çdo ndarje. Kodimi dhe shkallëzimi përshtaten brenda çdo pjese trajnimi. Zgjedhja e modelit dhe tuning bëhen me 2 517 klientët e trajnimit.
- **Çfarë mësoi K-Means?** Silueta zgjodhi dy grupe sipas veçorive. Grupi me përdorim më të ulët kishte 21.7% largime, tjetri 0.9%. ARI = −0.077 tregon përputhje të dobët me klasat reale.
- **Pse Random Forest?** Pati ROC-AUC mesatare 0.9826 në validim. Në test arriti 0.9949 ROC-AUC dhe 0.9137 F1. Nga 100 largime kapi 90 dhe dha 7 alarme të rreme. Grid Search zgjodhi konfigurimin fillestar. Tabela e testit përfshin të dy rreshtat për ta bërë krahasimin të verifikueshëm.

## Burimi i të dhënave

*Iranian Churn* (2020), UCI Machine Learning Repository. Skedari `Customer Churn.csv` shpërndahet siç është marrë nga UCI. Normalizimi i emrave të kolonave dhe përzgjedhja e veçorive bëhen në memorie. [Burimi dhe citimi](https://doi.org/10.24432/C5JW3Z) · [Licenca CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
