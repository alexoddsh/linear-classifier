# Projekt LINALG SF1672

Grupp 2 LP
Karl Alexander Oddshammar
Victor Colton Oddshammar
Jakob Bergström
Carl Kjellberg
Rasums Willén
Axel Ahldin

För att ladda ned datat kör:

```bash
python data.py
```

En gång för att hämta datan som som behövs.

Sen är det bara att köra

```bash
python -m classifier --model centroid --mode local
```

För att köra programmet med centroid metoden lokalt.

```bash 
python -m classifier --model lp --mode modal
```

OBS! Fungerar ej i nuläget bytat entrypoint, onödigt att fixa nu eftersom vi redan är klara.

För att köra det med LP metoden. Krävs att ni har modal. Kan göras lokalt men tar timmar... 
.env var USE_GPU måste vara set till 0 (local) eller 1 (modal). Notera ovan kör bara en run med valda hyperparams. 

För vår riktiga run finns även en entry point som man kan köra direkt i remote run som kör flera runs med olika gammas.
Modal autoscalar container use så på free tier bör 10 st containers smattra. 

Nuvarande val Acc centroid: 99.285714%
Nuvarande val Acc LP: 99.9212698%

