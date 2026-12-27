# Météo-France Unified API

API météo résiliente et standardisée pour la France, conçue pour tourner sur une VM **Oracle Cloud Ampere A1** (4 cœurs ARM64 / 24 Go de RAM depuis le 18/11/2026).

Elle remplace et fiabilise l'API officielle Météo-France en combinant :
1. **Open-Meteo auto-hébergé (France uniquement)** : modèles **AROME HD** (~1,5 km, 0–48 h) et **ARPEGE Europe** (~11 km, J+2 à J+4) fusionnés en une seule série horaire continue.
2. **Météo-France officielle (Portail API)** : la **pluie dans l'heure PIAF** (pas de 5 min), protégée par un cache persistant **SQLite WAL** (*Stale-While-Revalidate*) et un **Circuit Breaker**.

C'est la source météo interne de [Vigie](https://github.com/Axellum/vigie-api), qui reste la seule porte d'entrée (site, écrans, Home Assistant). Les **vigilances** et les **observations 6 min** de Météo-France sont lues par Vigie elle-même : elles ne passent plus par cette passerelle (retirées le 16/11/2026).

## Standards et normes appliqués
- **OpenAPI 3.1** (`/docs`, `/redoc`, `/openapi.json`)
- **RFC 9457** (`application/problem+json`) pour les erreurs levées par les routes ; une adresse inconnue garde la réponse de FastAPI
- **WMO 4677** (codes météo normalisés) & **ISO-8601 UTC**
- **Aucune donnée inventée** : une information absente ou indisponible vaut `null`.

## Endpoints principaux

| Route | Usage |
| :--- | :--- |
| `GET /v1/weather?lat=48.85&lon=2.35` | Endpoint unifié (actuel, pluie 1h, horaire fusionné, journalier) : heures en UTC, jours de la France (minuit à minuit, `Europe/Paris` ; décalés d'une heure après un changement d'heure à venir, Open-Meteo gardant un seul décalage par réponse) |
| `GET /v1/compact?lat=48.85&lon=2.35` | Payload condensé (< 4 Ko) pour ESP32 / LVGL / écrans domotiques |
| `GET /v1/rain-nowcast?lat=48.85&lon=2.35` | Pluie dans l'heure PIAF (tranches de 5 min datées de leur fin ; repli AROME HD 15 min) : lue par Vigie |
| `GET /v1/rain-nowcast/frames` | Échéances du run PIAF (pas de 5 min, jusqu'à +60 min par défaut, +90 min avec `METEO_PIAF_STEPS=18`) déjà en mémoire : heure du run, boîte France, légende et chemin des tuiles (503 sans run chargé) |
| `GET /v1/rain-nowcast/tiles/{epoch}/{z}/{x}/{y}.png` | Tuile PNG 256 px (Web Mercator, zooms 3 à 10) d'une échéance PIAF en mémoire, même palette que le radar (et même `?style=smooth`), transparente sans pluie ; `?run=` (le run lu dans `tile_path`) : immuable seulement si c'est le run qui l'a dessinée, sinon gardée 60 s, run dessiné dans `X-Piaf-Run` ; 404 hors run ou hors zooms, 503 sans run chargé |
| `GET /v1/forecast?...` | Proxy 100 % compatible avec la signature Open-Meteo ; avec `models=meteofrance_seamless` : AROME HD, AROME 2,5 km puis ARPEGE Europe, variable par variable (lu par Vigie pour la météo de la France) ; en-têtes `X-Cache-Status` (`fresh`, ou `stale` seulement si `METEO_PROXY_FORECAST_TTL_SECONDS` > 0), `X-Cache-Age` et `Cache-Control` (temps restant du cache ; `public, max-age=0` sans cache) |
| `GET /v1/shortterm?lat=48.85&lon=2.35` | Grêle, rafales, visibilité, type et cumul (mm) de précipitation des prochaines heures (jusqu'à 6 h, pas de 15 min) du modèle AROME-PI de Météo-France : une carte de la France par run en mémoire, 404 hors de la métropole et de la Corse, 503 sans run récent : lue par Vigie |
| `GET /v1/shortterm/grid?run=<secondes Unix>&step=1..24` | La pluie des 15 min d'une échéance AROME-PI sur toute la grille de la métropole et de la Corse (blocs de 0,04°, moyenne du bloc, mm), flottants de 16 bits du sud au nord compressés (zlib + base64), la grille déjà gardée pour `/v1/shortterm` ; sans `run`, le plus récent ; en-tête `X-Aromepi-Runs` (runs gardés), aussi sur le 404 d'un run pas encore lu ; réponse immuable : lue par la carte de la pluie au quart d'heure de Vigie, qui ne redemande plus le run au portail |
| `GET /v1/overseas?lat=14.6&lon=-61.0` | Prévision horaire AROME-OM de Météo-France pour un point d'outre-mer (température, humidité, vent, rafales, pression, nébulosité, pluie ; jusqu'à +48 h ; deux runs recollés) : 404 hors des fenêtres servies, 503 sans run récent : lue par Vigie |
| `GET /v1/station-daily?station=59343001&days=7` | Derniers jours mesurés par une station Météo-France (température minimale et maximale, pluie, vent moyen, rafale ; DPClim) : une commande par station et par jour (au plus une par heure tant que la réponse manque ou est incomplète), hier après 11 h 30 UTC, 503 si le portail ne répond pas : lue par Vigie |
| `GET /v1/forests?department=11` | Météo des forêts (danger de feux de forêt par département, niveaux 1 à 4, J+1 et J+2) : `status` `available` de juin à septembre, `out_of_season` sinon : lue par Vigie |
| `GET /v1/probabilities?lat=48.85&lon=2.35` | Probabilités des prévisions d'ensemble de Météo-France : PE-AROME (tranches de 3 h jusqu'à +51 h : pluie ≥ 1 et 5 mm, neige, rafales, grêle, orage) et PE-ARPEGE (24 h jusqu'à +96 h : pluie ≥ 1, 5, 10 et 20 mm), les cartes du dernier run en mémoire ; un run plus vieux que son âge de fraîcheur est encore servi, marqué `stale`, jusqu'à `METEO_PEAROME_SERVE_MAX_AGE_MINUTES` (36 h) et `METEO_PEARP_SERVE_MAX_AGE_MINUTES` (48 h) ; 404 hors de la métropole et de la Corse, 503 sans run assez récent des deux |
| `GET /v1/radar/frames` | Images de la mosaïque radar Météo-France (lame d'eau, métropole, une toutes les 5 min, 3 h gardées) : dates, zone couverte, modèle de chemin des tuiles (= `/v1/radar/france/frames`) |
| `GET /v1/radar/{area}/frames` | La même chose pour une zone : `france`, `antilles`, `reunion` ou `new-caledonia` (Météo-France), `europe` (composite OPERA d'EUMETNET, 5 min, 1 h gardée) ou `north-america` (mosaïque d'ECCC, 6 min, 1 h gardée) ; 404 sinon, 503 sans image |
| `GET /v1/radar/tiles/{epoch}/{z}/{x}/{y}.png` | Tuile PNG 256 px (Web Mercator, zooms 3 à 10) d'une image radar de la métropole, classes d'intensité en couleurs, transparente sans pluie ; `?style=smooth` : couleurs interpolées entre les classes (voir « Rendu continu ») ; l'adresse porte la date de l'image : réponse immuable |
| `GET /v1/radar/{area}/tiles/{epoch}/{z}/{x}/{y}.png` | La même chose pour une autre zone (outre-mer, `europe`, `north-america`, ou `france`) |
| `GET /v1/radar/{area}/computed/{start}/{end}/{epoch}/{z}/{x}/{y}.png` | Tuile d'une image **calculée** (pas mesurée) entre deux images complètes qui se suivent, une par minute (`computed` dans la liste des images) ; `?style=smooth` ; en-tête `X-Radar-Computed: 1` ; voir « Images calculées entre deux mesures » |
| `GET /v1/radar/antilles/nowcast?lat=&lon=` | Pluie des 30 prochaines minutes en un point de la Martinique ou de l'archipel de la Guadeloupe : la dernière image radar prolongée par le mouvement des averses, 6 pas de 5 min en mm/h (0 sous 0,5 mm/h, null hors couverture des radars), mouvement mesuré (`measured`, `kept`, `none`) ; 404 hors des îles servies, 503 sans image de moins de 15 min. Rien au-delà de 30 min |
| `GET /v1/marine?...` | Proxy compatible Open-Meteo (vagues, courants et température de la mer), avec cache SQLite |
| `GET /v1/health` | État de la base SQLite, des disjoncteurs et de chaque source, dernier pré-rendu des tuiles |
| `GET /metrics` | Compteurs Prometheus, sans donnée personnelle |

### Cache SQLite : appels partagés et purge

Les prévisions Open-Meteo de `/v1/weather` et `/v1/marine` passent par un cache SQLite (`app/cache.py`, durée de vie `METEO_FORECAST_TTL_SECONDS`, 15 minutes par défaut ; entrées périmées servies en panne jusqu'à `METEO_MAX_STALE_SECONDS`, 24 h par défaut ; `/v1/forecast` n'en a plus par défaut, voir plus bas). Quand plusieurs requêtes arrivent en même temps sur une clé froide ou périmée, **un seul appel part vers la source** (par clé et adresse) : les autres attendent sa réponse, et une panne n'est comptée qu'une fois par le disjoncteur. Une tâche de fond supprime toutes les 6 h (`METEO_CACHE_PURGE_INTERVAL_SECONDS`) les entrées plus vieilles que `METEO_MAX_STALE_SECONDS`, que plus rien ne peut servir ; les relevés DPClim et la météo des forêts, qui ont leur propre renouvellement, sont conservés.

**`/v1/forecast` sans cache SQLite** (défaut depuis le 18/12/2026, décision d'Axel) : sur la passerelle en service, `meteo_api_cache_requests_total{cache="sqlite_cache"}`
comptait 2 réponses relues dans le cache pour 7 856 lectures en 24 h (0,025 %). Le seul appelant, Vigie, garde déjà la réponse en mémoire 15 à 60 minutes et ne redemande
jamais la même clé avant 90 s ; chaque lecture ratée coûtait une lecture SQLite, ~145 Ko de JSON sérialisés et une transaction WAL validée, devant un Open-Meteo local qui
répond en quelques millisecondes. `METEO_PROXY_FORECAST_TTL_SECONDS` vaut donc `0` par défaut : cette route ne lit ni n'écrit `cache_entries` (`fetch_without_cache`,
`app/collectors/base.py`), et **ne sert jamais de réponse périmée** : si Open-Meteo ne répond pas, c'est un 503 (Vigie refuse déjà `X-Cache-Status: stale` et se rabat sur l'API
publique d'Open-Meteo). Les appels simultanés identiques restent regroupés en un seul appel amont. Le disjoncteur reste celui des deux processus (table `circuit_state`) : lu à
chaque appel, inscrit à chaque échec, remis à zéro dès qu'un succès suit un échec, et sinon réécrit au plus une fois par minute et par processus (de quoi garder un
`last_success_at` récent pour `/v1/health`), pas à chaque réponse. Pour retrouver l'ancien comportement (cache de 90 s et réponse périmée servie en panne) : `METEO_PROXY_FORECAST_TTL_SECONDS=90`
dans le `.env` de la racine du dépôt, celui que le Compose charge par `env_file: ../../.env` (le `deploy/oracle/.env` ne sert qu'à l'interpolation du Compose et n'arrive pas dans le conteneur), puis `docker compose up -d --no-deps meteo-api`. `/v1/weather`, `/v1/marine`, la pluie, DPClim, les forêts et la météo de Météo-France gardent leur cache.

Quand l'instance principale ne répond pas, l'adresse de secours (`OPEN_METEO_FALLBACK_URL`) est interrogée avant de servir une vieille réponse
gardée pour ce point ; celle-ci (`stale`) ne sert que si les deux sont en panne. Cela vaut pour `/v1/weather`, `/v1/compact` et la pluie
de repli, pas pour les proxys.

Un refus 400, 414 ou 422 vient de la demande (coordonnées hors du monde, variable inconnue) : il ne compte pas dans le disjoncteur,
commun à tous les clients. L'adresse de secours a son propre disjoncteur (`open-meteo-fallback`) : son succès n'efface plus les pannes
de l'instance principale. `/v1/health` ne dit « fresh » que si le dernier succès a moins de 24 h (PIAF : 1 h, DPClim : 48 h). Pour PIAF il faut aussi que le dernier run ait moins
de 30 min : un run paraît 10 à 13 min après son heure, toutes les 5 min ; au-delà de 30 min il en manque au moins deux, et 18 échéances ne couvrent plus l'heure
qui vient. `/v1/rain-nowcast` dit alors `stale` et donne l'heure du calcul (`run`), mais sert toujours les tranches à venir.

**Réponses prêtes** : `/v1/weather` et `/v1/compact` gardent les octets de leur réponse (table `ready_responses` de la même base, partagée
par les deux processus) le temps de leur `Cache-Control` (180 s) et jamais au-delà de l'heure ronde suivante : la requête suivante sur
le même point (mêmes `lat`, `lon`, `days`) reçoit ces octets tels quels, sans relire la prévision ni la réencoder (banc local du 29/11/2026
avec une vraie réponse Open-Meteo : 5,6 ms au lieu de 13,9 ms pour `/v1/weather`, client de test compris). Une réponse dont une source est
périmée ou absente n'est pas gardée. Sans prévision du tout, les deux routes répondent 503. Si seule la pluie manque, `/v1/compact`
répond avec `rain_1h_max` à `null` et `"missing": ["rain_nowcast"]`. Le `Cache-Control` d'une réponse prête est le temps qui lui reste.

**`Cache-Control` des proxys** : `/v1/forecast` et `/v1/marine` disent le temps qui reste à leur entrée de cache (`METEO_PROXY_FORECAST_TTL_SECONDS`, si > 0,
et `METEO_FORECAST_TTL_SECONDS`, 15 min, moins son âge) ; une réponse périmée, servie en panne, est en `no-cache`. Sans cache (`METEO_PROXY_FORECAST_TTL_SECONDS=0`,
le défaut), `/v1/forecast` répond `X-Cache-Status: fresh`, `X-Cache-Age: 0` et `Cache-Control: public, max-age=0`.

### Radar (lame d'eau)

`DPRadar/v1` (mosaïques `METROPOLE`, `ANTILLES`, `REUNION` et `NOUVELLE-CALEDONIE`, observation `LAME_D_EAU`, maille 500 m, HDF5) ne rend que la dernière image de chaque zone : une tâche de fond la lit
dès qu'une nouvelle est publiée (date lue dans un petit document JSON avant le fichier de 2 Mo), la range sur disque (`radar/` à côté
de la base, ~150 à 600 Ko par image selon la pluie, `METEO_RADAR_KEEP_MINUTES`, 180 par défaut) et les tuiles sont pré-rendues jusqu'au zoom 7 puis calculées à la demande (voir « Tuiles sur disque »)
(`app/radar_grid.py` : projection stéréographique polaire de la métropole et Mercator des trois zones d'outre-mer, écrites en numpy, pas de pyproj ; une zone a son dossier `radar/<zone>/`, la métropole garde `radar/`). Deux requêtes toutes les 5 minutes par zone, soit 8 pour les quatre. `METEO_RADAR_ENABLED=0` coupe les tâches, `METEO_RADAR_AREAS` (défaut `france,antilles,reunion,new-caledonia`) choisit les zones lues.
Source : Météo-France, Licence Ouverte 2.0 (jeu « Package Radar » de data.gouv.fr) ; crédit dans `/v1/radar/frames`.

**Pluie de la demi-heure aux Antilles** (`app/radar_nowcast.py`, `/v1/radar/antilles/nowcast`) : à chaque image ANTILLES, la passerelle
garde aussi ses mm (`ACRR`) dans une fenêtre de 160 km autour des deux îles (`radar/antilles/nowcast/`, 45 min gardées, ~10 à 100 Ko
par image) et y mesure le mouvement des averses de chaque île (corrélation croisée par FFT entre l'image et celles de t-15 et t-30 min,
sur un carré de 256 km réduit à 1 km, deux passes, moyenné avec le run d'avant). La pluie d'un point à +5... +30 min est lue dans la
dernière image en remontant ce mouvement (moyenne de 3 x 3 pixels) ; sous 0,5 mm/h le pas est dit sec. Méthode et seuil du banc
« pluie dans l'heure aux Antilles » du 28/11/2026 (variante « un vecteur par île ») : de 0 à 30 min, CSI 0,28 aux communes contre 0,14
pour la persistance et 0,01 pour AROME-OM horaire ; au-delà, 0,05 : rien n'est annoncé après 30 min. Le code a été rejoué sur les
140 images du banc : même verdict pluie/sec que le banc sur 99,97 % des pas, même score (CSI 0,32 contre 0,33 aux communes et
stations). Aucune requête de plus à Météo-France. `METEO_RADAR_NOWCAST_AREAS` (défaut `antilles`, vide = coupé) ; santé :
`vigie-radar-nowcast-antilles` dans `/v1/health`. `METEO_RADAR_NOWCAST_BLUR` (défaut `false`) remplace la moyenne de 3 x 3 pixels par une
moyenne pondérée de plus en plus large (écart-type de 1 km à +5 min, 4 km à +30 min) : gain mesuré sur les images de métropole de
MeteoNet (test de 2018, CSI 0,664 → 0,679 à 0,5 mm/h et 0,517 → 0,542 à 2 mm/h), pas encore mesuré aux Antilles, donc coupé.

### Radar hors de France (OPERA, GeoMet)

Deux zones de plus, dans la même chaîne (images gardées en codes d'intensité, mêmes palette et légende, tuiles pré-rendues
jusqu'au zoom 7), sans clé, dans `app/radar_world.py` et `app/collectors/radar_world.py` :

- **`europe`** : le composite européen **OPERA** d'EUMETNET (CC BY 4.0), lu par l'API Open Radar Data de MeteoGate en anonyme
  (`METEO_OPERA_API_URL`) : une requête donne les liens des derniers composites, puis le fichier est lu là où l'API l'indique (le
  30/11/2026, sur le stockage de secours d'EUMETNET). Le seul produit à 1 km et 5 min est la **réflectivité maximale** (`DBZH`,
  HDF5 de 2,2 Mo, publié ~4,2 min après sa fin, ~650 Mo par jour) : les dBZ deviennent des classes de pluie par Marshall-Palmer
  (Z = 200 R^1,6, la relation du `RATE` d'OPERA), rien sous 15 dBZ (seuil mesuré contre le `RATE` d'OPERA, voir l'en-tête du module).
  C'est la pluie la plus forte de la colonne : elle dépasse de 0,6 à 1,1 classe la pluie de surface d'OPERA là où les deux pleuvent.
  **La zone servie est une fusion** (`app/radar_merge.py`, depuis le 18/12/2026) : la lame d'eau de Météo-France là où elle mesure
  (500 m, son masque de couverture est écrit à chaque image dans `radar/coverage.cov`), OPERA abaissé d'une classe partout ailleurs, et
  un mélange sur ~10 km au bord, qui commence à ~25 km à l'intérieur de la couverture (la lame d'eau y sous-estime la pluie : mesuré le
  18/12 sur 4 images, 2 à 8 % de points mouillés contre 12 à 18 % pour OPERA dans cette bande). Une image d'Europe n'est annoncée que
  quand la lame d'eau de la même date est là (ou après 10 min sans elle), car l'adresse d'une tuile ne change plus.
  Passé ces 10 min, le choix est gardé sur disque pour les deux processus (`france-choice/`) : une lame d'eau très en retard n'entre plus dans une image déjà servie. Sans la métropole
  dans `METEO_RADAR_AREAS`, ou sans clé, c'est OPERA seul. La santé reste `opera-radar-europe`.
- **`north-america`** : la mosaïque nord-américaine d'**ECCC** (`RADAR_1KM_RRAI` de GeoMet WMS, `METEO_GEOMET_WMS_URL`), radars du
  Canada et des États-Unis, 1 km, toutes les 6 minutes. GeoMet ne sert que des images : une image entière de la grille (Web Mercator
  au zoom 6, 5 477 x 3 394, ~1,7 km au sol à 45° N) est demandée à la date de la dernière, avec le style discret dont chaque couleur
  est une tranche de mm/h ; une image aux couleurs inconnues est refusée. Licence d'utilisation finale du serveur de données d'ECCC
  (usage commercial permis, mention dans `attribution`).

`METEO_RADAR_WORLD_AREAS` (défaut `europe,north-america`, vide = coupé), `METEO_RADAR_WORLD_KEEP_MINUTES` (défaut 60 : la carte n'en
montre que 35 min) ; dossiers `radar/europe/` et `radar/north-america/` ; santé : `opera-radar-europe` et `eccc-radar-north-america`.

Coût mesuré le 30/11/2026 sur de vrais fichiers (`tools/measure_radar_world.py`, PC de développement ; la même mesure de la
métropole y prend 0,50 s contre 1,19 s sur la machine de production) :

| Zone | Lecture | Pic de mémoire | Image gardée | Pré-rendu z3-z7 |
|---|---|---|---|---|
| métropole (référence) | 0,19 s | 53 Mo | 59 Ko | 146 tuiles, 0,50 s, 11 Ko |
| `europe` (pluie sur 3,1 % de la grille) | 0,28 s | 68 Mo | 291 Ko | 1 438 tuiles, 6,2 s, 508 Ko |
| `north-america` (3,0 %) | 0,32 s | 155 Mo | 279 Ko | 1 645 tuiles, 3,8 s, 433 Ko |

Soit, à la vitesse de la production estimée par le rapport de la métropole (x 2,4) : ~15 s de calcul toutes les 5 min pour l'Europe
et ~9 s toutes les 6 min pour l'Amérique du Nord, dans le fil de pré-rendu de priorité basse (~8 % d'un cœur) ; une image de 17 à
19 Mo en mémoire (deux par processus et par zone) ; ~0,7 Go lus par jour ; une dizaine de Mo sur disque pour l'heure gardée.

### Images calculées entre deux mesures

Une image radar arrive toutes les 5 ou 6 minutes : l'animation saute de l'une à l'autre. Entre deux images qui se suivent
(15 minutes d'écart au plus), la passerelle peut dessiner une image par minute (`app/radar_motion.py`) : le mouvement des averses est
cherché une fois par paire dans les deux sens (`app/radar_optflow.py`, sur une grille réduite à ~4 km), puis chaque tuile lit les deux
images le long de ce mouvement et les mélange. **Ce sont des images calculées, pas des mesures** : elles ont leurs propres adresses,
`frames` ne les contient jamais, la liste les annonce à part (`computed`), et un client doit le dire à côté de l'image. Sans mouvement
trouvé, c'est un simple fondu. Une averse née ou morte entre deux images apparaît ou s'efface en fondu : rien ne dit quand.

Mesuré le 22/12/2026 sur 9 images d'OPERA et 7 d'ECCC d'un seul matin (PC de développement) en cachant des images pour les comparer
aux calculées, part commune des pixels à 0,5 mm/h et plus : à 10 min d'écart en Europe 0,79 (simple fondu 0,75), à 15 min 0,78 (0,71) ;
en Amérique du Nord, à 12 min 0,58 (0,52), à 18 min 0,54 (0,49). C'est peu d'images : un ordre de grandeur, pas une garantie.

Coût, même PC : 1,2 à 1,7 s par paire, préparé dans le fil de priorité basse à l'arrivée d'une image, ~2 Mo sur disque
(`motion.npz`, dans le dossier des tuiles de la seconde image, supprimé avec elle). Un seul mouvement est cherché à la fois, les deux
processus confondus (`motion.lock` dans le dossier des tuiles) : il prend jusqu'à ~190 Mo. Une tuile est dessinée à la demande puis
gardée : ~20 ms de processeur en Europe sur ce PC, vraies images (une tuile mesurée : ~7 ms). Un seul fil par processus les dessine, de
priorité basse, une paire d'images à la fois (`app/computed_tiles.py`) : les tuiles d'une même paire partagent la lecture de ses images.
Une tuile qui a attendu 6 s (Vigie abandonne à 8 s) répond 503 et n'est pas dessinée. `METEO_RADAR_COMPUTED=0` coupe tout.

Les tuiles calculées de la métropole sont dessinées d'avance, dans le rendu continu, des zooms 3 à 8 (`METEO_RADAR_COMPUTED_AHEAD_MAX_ZOOM`,
0 = aucune) : à chaque nouvelle image, celles des minutes entre elle et la précédente, dans le même fil de priorité basse et par un seul des deux
processus. Au zoom 8 un pixel vaut ~400 m, moins qu'une maille du radar : plus près, un client a intérêt à agrandir ces tuiles plutôt qu'à en demander
d'autres. Ailleurs en Europe et sur les autres zones, elles restent dessinées à la première demande. Mesuré le 22/12/2026 sur 3 paires d'images d'un
matin de pluie (PC de développement) : 696 tuiles, 13 à 14 s de processeur et ~3,9 Mo sur disque par image de 5 minutes, soit ~50 Mo pour l'heure
gardée ; jusqu'au zoom 7, 212 tuiles, 4,5 s et ~1,4 Mo. Le pic de mémoire reste celui de la recherche du mouvement. Durée sur la machine de production :
dans `tile_prerender` de `/v1/health` (`computed-europe`).

### Pluie apprise aux pluviomètres (en ombre, rien n'est servi)

Le radar mesure la pluie en l'air : une partie n'atteint pas le sol. `app/rain_model.py` calcule, à l'emplacement des 1 724 pluviomètres
publics de Météo-France, la probabilité qu'il pleuve au sol maintenant et dans chacune des trois demi-heures qui suivent. **Ce sont des
calculs, pas des mesures, et aucune route ne rend ces probabilités pour l'affichage** : elles sont rangées dans `rain-shadow/<jour>/<fin du cumul>.npz`, à côté de la base,
avec ce que dit la règle « il pleut » de Vigie sur la même image, pour être comparés plus tard aux pluviomètres. Données, notes et limites
du modèle : [`app/data/rain-model.md`](app/data/rain-model.md).

`GET /v1/rain-model/inputs` rend à vigie-api, et à elle seule, le fichier de la dernière image (`rain-shadow/latest.npz`, ~120 Ko) : les 52 entrées
tirées du radar à chaque pluviomètre, et 12 nombres qui disent si les averses qui viennent grossissent ou faiblissent. Vigie y ajoute l'air et la pluie des stations, qu'elle lit déjà, et refait le calcul, lui aussi en ombre.
404 quand le calcul est coupé.

Coupé par défaut ; `METEO_RAIN_MODEL_SHADOW=1` l'allume. Le calcul suit les tuiles de chaque image de la métropole, dans le même fil de
priorité basse et dans un seul des deux processus. **Aucune requête de plus** vers le portail : il relit les images déjà gardées. Une image
absente (t, t-5, t-10 ou t-15 min) : rien n'est écrit. Mesuré le 22/12/2026 sur une scène inventée (PC de développement) : 1,3 à 1,5 s de
processeur et 81 Mo au pic par image (88 pour la première), ~8 Mo gardés, ~10 Ko sur disque (~3 Mo par jour, `METEO_RAIN_MODEL_KEEP_DAYS`, 30 jours par défaut).

### Tuiles de la pluie prochaine (PIAF)

Les routes `/v1/rain-nowcast/frames` et `/v1/rain-nowcast/tiles/{epoch}/{z}/{x}/{y}.png` réutilisent directement les grilles PIAF (`PiafRun`, pas de 5 min, `METEO_PIAF_STEPS` échéances) déjà gardées en mémoire pour `/v1/rain-nowcast` : aucune requête supplémentaire vers le portail Météo-France. Les deux processus de la passerelle (`uvicorn --workers 2`) ont chacun leur carte en mémoire mais **ne téléchargent un run qu'une fois** : un verrou de fichier fait télécharger l'un des deux, qui range le run dans `piaf/` à côté de la base (`app/piaf_store.py`, un `.npz` compressé par run, les 2 derniers gardés, `METEO_PIAF_DIR` et `METEO_PIAF_KEEP_RUNS`), et l'autre le relit. Si ce dossier est inutilisable, chaque processus télécharge de son côté, comme avant. Les tuiles PNG 256 px (Web Mercator, zooms 3 à 10) sont pré-rendues après chaque run jusqu'au zoom 7 et rendues à la demande au-delà, gardées sur disque (`app/piaf_grid.py`, voir « Tuiles sur disque ») avec la même échelle d'intensité et la même palette que la mosaïque radar ; les deux routes répondent `503` tant qu'aucun run PIAF n'a été chargé en mémoire (sauf une tuile demandée avec `?run=` déjà sur disque).
Source : Météo-France, prévision immédiate PIAF (`portail-api.meteofrance.fr`) ; crédit dans `/v1/rain-nowcast/frames`.

### AROME-PI (grêle, rafales, visibilité, type de précipitation)

`aromepi/1.0` (WCS `MF-NWP-HIGHRES-AROMEPI-001-FRANCE-WCS`) : un run par heure, publié échéance après échéance, complet une vingtaine de minutes
après son heure (relevé le 18/11/2026) ; 24 échéances de 15 minutes (jusqu'à +6 h). Le WCS ne rend **qu'une échéance par requête** : un run coûte
5 produits x 24 échéances = 120 requêtes de la carte de la France (3,5 Mo chacune), espacées (`METEO_AROMEPI_REQUESTS_PER_MINUTE`, 20 par défaut)
pour laisser le quota de 50 par minute à PIAF et au radar. Chaque carte est réduite aussitôt à des blocs de 4 x 4 nœuds (0,04°, le pire du bloc :
maximum pour les rafales et la grêle, minimum pour la visibilité, nœud central pour le type de précipitation sauf verglas ou grêle qui l'emportent ; la **moyenne** pour le cumul de
précipitation des 15 min, une quantité et pas un danger), la grille d'un run tient dans 21 Mo ; les 3 derniers runs complets sont gardés sur disque (`aromepi/` à côté de la base) et un verrou de fichier
fait télécharger un seul des deux processus. Un run incomplet n'est jamais servi. `METEO_AROMEPI_ENABLED=0` coupe la tâche.
Mesure contre les stations au sol : `python tools/measure_aromepi.py --day AAAA-MM-JJ --hours 2-8` (clé dans `VIGIE_METEOFRANCE_API_KEY`).
Source : Météo-France, modèle AROME-PI, Licence Ouverte Etalab 2.0 (document de licence de l'API sur le portail, lu le 18/11/2026 ; voir l'ADR 0031 de vigie-api).

### Prévisions d'ensemble (PE-AROME, PE-ARPEGE : probabilités)

`pearome/1.0` : 4 runs par jour (03, 09, 15, 21 h UTC), échéances horaires jusqu'à +51 h, **probabilités déjà calculées** par Météo-France, une carte par seuil
et par échéance (0,8 Mo) : 7 produits x 17 tranches de 3 h = 119 requêtes par run, réduites à des blocs de 5 km (moyenne). `pearpege/1.0` : 4 runs par jour
(00, 06, 12, 18 h UTC), **un service par membre** (`PEARP000` à `PEARP034`, 35 membres) et des valeurs : le cumul de 24 h de chaque membre à +24, +48, +72
et +96 h (140 requêtes), et la probabilité d'un seuil est la part des membres qui le dépassent. Avec une emprise (`subset` de latitude et de longitude), ce WCS répond
`400 « Lat and long parameters are not allowed »` à une requête valable deux fois sur trois (jusqu'à 7 de suite) : PE-ARPEGE est donc lu **sans emprise** (toute l'Europe,
0,8 Mo par carte, 110 Mo par run) et découpé sur place ; PE-AROME garde l'emprise et rejoue ces 400 quand ils viennent. Requêtes espacées (`METEO_PEAROME_REQUESTS_PER_MINUTE`, 12 ; `METEO_PEARP_REQUESTS_PER_MINUTE`, 10),
un seul processus télécharge (verrou de fichier), les derniers runs complets sont gardés sur disque (`pearome/` et `pearp/` à côté de la base), un run incomplet
n'est jamais servi, mais ses cartes déjà lues sont gardées (`partial/<run>/`) : un redémarrage reprend où il en était. `METEO_PEAROME_ENABLED=0` et `METEO_PEARP_ENABLED=0` coupent les tâches. Mesure contre les stations au sol :
`python tools/measure_ensemble.py --day AAAA-MM-JJ --ends 3-9` (clé dans `VIGIE_METEOFRANCE_API_KEY`).
Source : Météo-France, prévisions d'ensemble PE-AROME et PE-ARPEGE, Licence Ouverte Etalab 2.0 (document de licence de chaque API sur le portail, lu le 18/11/2026) :
la source et la date du run sont à citer, les données ne sont pas altérées (voir l'ADR 0032 de vigie-api).

### AROME-OM (prévisions de l'outre-mer)

`DPPaquetAROME-OM/v1`, paquet `SP1` : un modèle par territoire (Antilles, Guyane, océan Indien, Nouvelle-Calédonie, Polynésie), grille de 0,025°, 4 runs par jour
(00, 06, 12, 18 h UTC), 49 échéances horaires (+0 h à +48 h), **un fichier GRIB2 CCSDS de 1,5 à 12 Mo par échéance et par territoire** (245 requêtes et ~1,1 Go par run,
espacées par `METEO_AROMEOM_REQUESTS_PER_MINUTE`, 10 par défaut). Un run est listé 6 h 20 après son heure et complet vers 8 h (relevé le 18/11/2026) : le délai par défaut est de 8 h 30.
Seules des **fenêtres** autour des îles sont gardées (`app/aromeom_grid.py` : Guadeloupe et Martinique, Saint-Martin et Saint-Barthélemy, Guyane, La Réunion, Mayotte,
Nouvelle-Calédonie, îles de la Société, Tuamotu de l'ouest, Australes ; dessinées à la main, sans masque terre-mer) : 80 Mo par run sur disque (`aromeom/`, 2 runs gardés),
lus en `mmap`. Une lecture interrompue reprend où elle en était, 3 min après son échec : les échéances déjà lues sont gardées à côté (le territoire en cours seulement).
La pluie du modèle est un cumul depuis le début du run : la pluie horaire est la différence de deux échéances. Les Marquises, Gambier, Wallis-et-Futuna,
Saint-Pierre-et-Miquelon et les TAAF ne sont pas couverts. `METEO_AROMEOM_ENABLED=0` coupe la tâche. Décodage CCSDS : `imagecodecs` (libaec).
Source : Météo-France, modèle AROME Outre-mer, Licence Ouverte Etalab 2.0 (document de licence de l'API sur le portail, lu le 18/11/2026).

### Relevés de stations (DPClim) et Météo des forêts

`DPClim/v1` est asynchrone : `commande-station/quotidienne` (202 et un numéro) puis `commande/fichier` (204 tant que ce n'est pas prêt, 201 avec le CSV ; 1,6 s relevé le 18/11/2026). Hier n'est disponible qu'après 11 h 30 UTC. Le cache garde, par station, les 14 derniers jours (base SQLite, clé `dpclim:<id>`) et n'est refait qu'une fois par jour. Une réponse vide, incomplète ou illisible n'efface jamais un jour déjà mesuré encore dans ces 14 jours (une ligne entière aux valeurs vides est prise comme une correction de la source) : il reste servi, et la station est redemandée au plus une fois par heure ; une station devenue muette se vide à mesure que ses jours sortent de la fenêtre. Les commandes sont étalées (`METEO_DPCLIM_COMMANDS_PER_MINUTE`, 6 par défaut et par processus) et une commande qui attendrait plus de `METEO_DPCLIM_MAX_WAIT_SECONDS` est refusée (503). Une valeur au code qualité 2 (« douteuse ») est écartée et nommée dans `doubtful`. `METEO_DPCLIM_ENABLED=0` coupe la route.

`DPMeteoForets/v1` : le fichier `carte/encours` (CSV des 96 départements) n'existe que de juin à septembre ; hors saison le portail répond 404, la route répond `out_of_season` et la santé reste « fresh » (contrôle toutes les 6 h, toutes les 30 min en saison). Le format est celui de l'échantillon publié par Météo-France sur data.gouv.fr (22/05/2024) : **le fichier servi aujourd'hui n'a pas pu être lu hors saison**. S'il est illisible (aucun département ou aucun niveau), la dernière carte lisible reste 12 h, puis la route répond 503, et un tableau CSV (`;` ou `,`) publié n'est jamais dit `out_of_season`. `METEO_FORESTS_ENABLED=0` coupe la tâche.
Source : Météo-France, données climatologiques de base et Météo des forêts, Licence Ouverte Etalab 2.0 (document de licence de chaque API sur le portail, lu le 18/11/2026).

### Quota du portail Météo-France : un limiteur commun

La clé a **50 requêtes par minute**, pour tous les produits ensemble, alors que la somme des plafonds propres à chaque collecteur
(`METEO_*_REQUESTS_PER_MINUTE`) la dépasse déjà et que chacun des deux processus compte de son côté. `app/quota.py` ajoute une comptabilité
commune, dans un petit fichier SQLite (`meteofrance_quota.db`, à côté de la base du cache) lu et écrit sous `BEGIN IMMEDIATE`, branchée en
crochet httpx sur toute requête vers `meteofrance.fr` (les rythmes propres à chaque collecteur restent : ils règlent le partage, le limiteur garantit la somme) :

- fenêtre glissante de **45 requêtes sur 60 s** (une marge de 5 sous le quota) ;
- les produits « en gros » (prévisions d'ensemble, AROME-PI, AROME-OM) ne prennent que 30 de ces places : 15 restent à la pluie PIAF, au radar, à DPClim et aux forêts ;
- au moins 0,25 s entre deux requêtes : le premier tour au démarrage s'étale au lieu de partir en rafale ;
- un **429** bloque, pour les deux processus, les requêtes **vers la même API** (`pearome`, `piaf`, `DPRadar`...) pendant le `Retry-After` du portail (sans lui : 30 s, puis le double à chaque refus de suite, 120 s au plus pour la pluie PIAF, le radar, DPClim et les forêts, 30 min pour les produits en gros quand on ne sait pas d'où vient le refus, **5 min** quand son corps dit `868500 Synopsis backend error` : un refus du serveur de données de Météo-France, limité derrière le portail, qui va et vient (PE-AROME le 25/11 au soir, même à une requête toutes les 5 min, alors que notre clé y a 900 requêtes par minute ; une limite commune à tous les utilisateurs est probable, pas prouvée) ; une réponse acceptée remet le compte à zéro) : on attend, on ne reboucle pas, et la pluie PIAF ou le radar ne paient pas le refus d'une prévision d'ensemble. Chaque 429 est écrit au journal avec les requêtes parties dans la minute (toutes, et vers cette API), les en-têtes de limite du portail s'il en donne et les codes lus dans le corps du refus.

Le fichier survit à un redémarrage du conteneur (le quota déjà consommé reste compté). Le limiteur ne voit pas un autre programme qui utiliserait la même clé : c'est la raison de la marge.

### Rendu continu (`?style=smooth`)

Une image radar est gardée sur une échelle fine d'un octet par pixel (`app/radar_scale.py` : 240 paliers logarithmiques d'environ 3 %, dont
les seuils de la légende), et plus seulement en neuf classes. Les tuiles existent alors en deux rendus :

- **`classes`** (le défaut) : une couleur par classe, au bit près les tuiles d'avant. `vigie-api` relit ces couleurs pour « il pleut maintenant » ;
- **`smooth`**, pour les cartes : la couleur est interpolée entre les seuils, et vaut celle de la légende à chaque seuil. Rien n'est
  dessiné sous 0,1 mm/h et les pixels colorés sont exactement ceux de `classes`. Aux zooms interpolés, l'opacité descend sur le bord de la pluie faible, à
  l'intérieur de la zone mouillée. Aux zooms larges (image réduite : moins de 7 pour la métropole, 6 pour OPERA, 5 pour l'Amérique du Nord) chaque
  pixel garde l'intensité maximale de son bloc : interpoler y étalerait la pluie ou affaiblirait les averses.

Mesuré le 22/12/2026 (PC de développement, quatre images réelles du radar allemand DWD posées sur nos grilles) : même mémoire par image (12 Mo pour la
métropole), 0,6 à 2,3 ms par tuile radar contre 0,6 à 1,6 ms ; une tuile pluvieuse pèse 1,2 à 3 fois plus (1 à 10 Ko contre 0,3 à 3,5 Ko), une image
gardée sur disque 1,3 à 2,2 fois plus.

### Tuiles sur disque, pré-rendues (radar et PIAF)

Les tuiles PNG sont gardées **sur disque** (`app/tile_store.py`, `tiles/` à côté de la base, `METEO_TILES_DIR`), partagées par les deux processus et
toujours là après un redémarrage : `tiles/style-<palette>/piaf/<run>/<échéance>/<z>/<x>/<y>.png` et `tiles/style-<palette>/radar/<zone>/<image>-<date du fichier>/<z>/<x>/<y>.png`
(une tuile sans pluie est un fichier vide ; les tuiles du rendu continu sont dans un sous-dossier `smooth/`). Tout ce qui décide de l'image est dans le chemin : un nouveau run ou une nouvelle image radar ne resert jamais une ancienne tuile.

Juste après chaque nouveau run PIAF et chaque nouvelle image radar (les quatre zones), un fil de priorité basse dessine, dans le rendu continu, les zooms 3 à 7
(`METEO_TILES_PRERENDER_MAX_ZOOM`) de toute la zone couverte, pour toutes les échéances ; les zooms 8 à 10 et les tuiles en classes sont dessinés à la première demande puis
gardés au même endroit. Un verrou de fichier fait travailler un seul des deux processus. Le dossier du run PIAF précédent est supprimé quand le
suivant est complet ; celui d'une image radar quand l'image est purgée (3 h). Au démarrage, la dernière image de chaque zone est complétée si besoin.
Une tuile PIAF demandée avec `?run=` est lue sur disque sans attendre le run en mémoire. Les adresses et les en-têtes de cache HTTP ne changent pas.
Le dernier pré-rendu de chaque sorte (`piaf`, `radar-<zone>`, `computed-<zone>` : tuiles, sans pluie, secondes, Ko) est dans `tile_prerender` de `/v1/health`, pour le
processus qui répond (informatif, sans effet sur `status`).

Banc du 29/11/2026 sur la machine de production (arm64), vraies données du matin : un run PIAF de 12 échéances = 744 tuiles en 2,8 s et ~2,3 Mo
(le run de 18 échéances en service : ~4,2 s et ~3,4 Mo, extrapolé) ; une image radar de la métropole = 146 tuiles en 1,1 s et ~0,23 Mo ; Antilles 30 tuiles
en 0,24 s. Soit quelques secondes de calcul toutes les 5 minutes et une vingtaine de Mo sur disque pour les 3 h de radar, sans les tuiles calculées de la métropole (~50 Mo de plus, voir « Images calculées »). Jusqu'au zoom 8, le run PIAF
de 12 échéances prenait 5,2 s et l'image de la métropole 3,4 s : le pré-rendu s'arrête à 7.

### Retard de la boucle d'événements de chaque processus (métriques Prometheus)

`GET /metrics` expose deux séries qui disent combien de temps la boucle `asyncio` d'un processus a été occupée ou bloquée, sur le modèle de `vigie_api_asyncio_event_loop_lag_*`
de Vigie. Le `lifespan` de **chaque** processus `uvicorn` (`--workers 2`) lance son échantillonneur (`app/metrics.py`) : il dort 0,5 s et note de combien il se réveille en retard
(`max(0, monotonic() - attendu)`), puis s'arrête avec le processus. La CPU de la passerelle est déjà suivie par l'exporteur des cgroupes (`vigie_container_cpu_usage_seconds_total`) :
aucun collecteur de processus n'est ajouté (avec deux processus, il ne montrerait que celui qui répond au scrape).

| Série | Type | Lecture |
| :--- | :--- | :--- |
| `meteo_api_asyncio_event_loop_lag_seconds` | jauge, `multiprocess_mode="max"` | dernier retard mesuré : le pire des deux processus au moment du scrape (pas d'étiquette `pid`) ; un blocage survenu entre deux scrapes n'y est pas |
| `meteo_api_asyncio_event_loop_lag_histogram_seconds` | histogramme (seaux 1, 5, 10, 25, 50, 100, 200, 500 ms et 1 s) | un échantillon toutes les 0,5 s et par processus, les deux processus additionnés : la part des tours en retard se lit avec `rate(..._bucket)` |

En mode multi-processus (`PROMETHEUS_MULTIPROC_DIR`, fixé par le `Dockerfile` et vidé à chaque démarrage du conteneur), la jauge `max` garde la dernière valeur d'un processus mort
jusqu'au prochain démarrage du conteneur : pour une alerte, s'appuyer sur l'histogramme. Sans cette variable (mode mono-processus), les mêmes séries sont dans le registre habituel.

### Réglages de la passerelle (variables d'environnement)

| Variable | Défaut | Rôle |
| :--- | :--- | :--- |
| `METEO_TILES_DIR` | `tiles/` à côté de la base | Tuiles PNG radar et PIAF sur disque (les deux processus) ; `METEO_TILE_CACHE_MB` n'est plus lu |
| `METEO_TILES_PRERENDER_MAX_ZOOM` | `7` | Dernier zoom pré-rendu après chaque run PIAF et chaque image radar (à partir de 3) ; `0` à `2` coupent le pré-rendu |
| `METEO_LOG_LEVEL` | `INFO` | Niveau du journal de la passerelle (`WARNING` : les pannes seulement) |
| `METEO_RADAR_COMPUTED_AHEAD_MAX_ZOOM` | `8` | Dernier zoom des tuiles calculées de la métropole dessinées d'avance ; `0` : à la première demande, comme ailleurs |
| `METEO_RAIN_MODEL_SHADOW` | `0` | `1` : pluie apprise calculée en ombre à chaque image radar de la métropole, rangée sans être servie |
| `METEO_RAIN_MODEL_KEEP_DAYS` | `30` | Jours gardés de ce calcul (1 à 90) |
| `METEOFRANCE_QUOTA_PER_MINUTE` | `45` | Requêtes par minute vers le portail Météo-France, tous produits et processus ; `0` coupe le limiteur |
| `METEOFRANCE_QUOTA_RESERVE` | `15` | Places gardées à PIAF, au radar, à DPClim et aux forêts (les produits « en gros » n'ont que `limite - réserve`) |
| `METEOFRANCE_QUOTA_MIN_GAP_MS` | `250` | Écart minimal entre deux requêtes vers le portail |
| `METEOFRANCE_QUOTA_PATH` | `meteofrance_quota.db` à côté de la base | Fichier du quota partagé |
| `METEO_PROXY_FORECAST_TTL_SECONDS` | `0` | Durée du cache SQLite de `/v1/forecast` : `0` = ni lecture ni écriture, jamais de réponse périmée (503 si Open-Meteo ne répond pas) ; `90` = l'ancien cache, avec la réponse périmée servie en panne |
| `METEO_PIAF_STEPS` | `12` dans le code, **18 en service** | Échéances PIAF lues par run (pas de 5 min : 12 = +1 h, 18 = +1 h 30) ; le service le fixe à 18 (environnement du déploiement) |

Les autres réglages (adresses, âges maximaux, zones, activation de chaque source) ont leur défaut et leur commentaire dans
[`app/config.py`](app/config.py).

Le défaut du code (12) n'est pas changé : le service tourne avec `METEO_PIAF_STEPS=18`, ce qui fait 18 cartes téléchargées par run PIAF au lieu de 12.

## Licence

Le code est un logiciel libre sous [licence GNU Affero GPL, version 3 ou suivante](LICENSE) (texte en anglais). En bref (c'est
le texte de la licence qui compte) :

- utilisez-le, modifiez-le et faites-le tourner pour vous comme vous voulez ;
- si vous le transmettez, ou si vous ouvrez à d'autres, par le réseau, une version que vous avez modifiée, proposez-leur son
  code source sous la même licence ;
- ce qui a été publié sous licence MIT avant ce changement le reste ;
- la licence ne donne pas le droit de prendre le nom Vigie ou son logo comme marque : merci de donner un autre nom à une
  version modifiée.

Copyright © 2026 Axel Duviella. <!-- vie-privee-ok -->

**Les données n'en font pas partie** : elles gardent les conditions de leurs fournisseurs, dont le crédit est dans les réponses
et dans les parties ci-dessus. Le modèle `app/data/rain-model.npz`, appris ici, est sous la licence du code ; les données ouvertes
qui ont servi à l'apprendre sont créditées dans [`app/data/rain-model.md`](app/data/rain-model.md).
[Open-Meteo](https://github.com/open-meteo/open-meteo), que la passerelle interroge par le réseau, est un projet à part, avec sa propre licence.

## Développement & Tests locaux (Windows PowerShell)

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```

## Déploiement sur Oracle Cloud (Ampere A1 : 4 cœurs ARM64 / 24 Go de RAM)

1. Ouvrir les ports `80` et `443` dans la *Security List* OCI.
2. Sur la VM Ubuntu/Debian ARM64 :
   ```bash
   git clone https://github.com/Axellum/vigie-meteo meteo_france_api
   cd meteo_france_api/deploy/oracle
   chmod +x setup.sh && ./setup.sh
   # Configure .env (METEOFRANCE_API_KEY; METEO_API_KEY is optional/opt-in). Exposing it needs your own reverse proxy: `Caddyfile` is an example, this compose does not start it
   docker compose up -d --build
   ```
   > **Security & Port Binding**: Published ports in `deploy/oracle/docker-compose.yml` (`8080`, `8081`, `8000`) default to `127.0.0.1` (`METEO_BIND_IP` may be set in `.env` to a private WireGuard/bridge IP only if required by remote WireGuard/Podman consumers). `METEO_API_KEY` is **optional/opt-in**: leave it empty for local or private `vigie-api` usage (since `vigie-api` does not send `X-API-Key`), and set a strong key if exposing `meteo-api` publicly via Caddy or untrusted networks.

### Relief et AROME 2,5 km du serveur France (30/11/2026)

Deux écarts avec le `meteofrance_seamless` de l'API publique d'Open-Meteo, corrigés le 30/11/2026 :

- **Relief à 90 m** : le serveur France n'avait pas `copernicus_dem90`. L'altitude d'un point était celle de la maille du
  modèle (Chamonix : 1 046 m, contre 1 034 m au public et sur le serveur monde), sans correction de la température.
  `open-meteo-api` lit maintenant celui du serveur monde (`OM_WORLD_DATA`, 9,8 Go), en lecture seule, sans second
  téléchargement. Sans le disque du monde, Docker crée un dossier vide à cet endroit (cas non essayé avec Open-Meteo).
- **AROME 2,5 km** (`meteofrance_arome_france0025`) : il donne la nébulosité totale, la pression et le rayonnement,
  qu'AROME HD n'a pas ; ces champs venaient d'ARPEGE à 11 km. ≈ 0,35 Go par run toutes les 3 h, ≈ 0,8 Go de disque
  (estimation par le listing du bucket, qui retombe sur la taille réelle d'AROME HD et d'ARPEGE Europe).

Pas copiés, alors que `meteofrance_seamless` les lit aussi : ARPEGE monde (en France, mêmes variables et même horizon
qu'ARPEGE Europe) et AROME 2,5 km au quart d'heure (Vigie et la passerelle n'y demandent que la pluie, qu'AROME HD donne).

### Cadence de la synchro France (18/12/2026)

`open-meteo-sync` relève le bucket toutes les 10 minutes (`--repeat-interval 10`), au lieu de 60.

**Pourquoi.** AROME HD au quart d'heure (`meteofrance_arome_france_hd_15min`) a un run par heure. Ce run change la pluie
au quart d'heure et les premières heures de `meteofrance_seamless`. À 60 minutes, il arrivait jusqu'à une heure après sa
mise en ligne : le run de 11 h du 18/12/2026 était sur le bucket à +32,7 min et sur Oracle à +57,4 min. Écart entre la
mise en ligne (`last_run_modification_time` de `meta.json`) et l'arrivée sur Oracle (`last_run_availability_time`) le
même jour : 24,7 min pour le run de 11 h, 28,6 min pour celui de 14 h, 23,2 min pour celui de 15 h (en ligne à
15 h 36 min 42 s UTC, sur Oracle à 15 h 59 min 55 s). Ce retard va de 0 à 60 min selon l'heure du tour, qui recule à
chaque tour de la durée de ce tour (28 s de médiane).

**Ce que fait un tour** (Open-Meteo 1.8.0, `Sources/App/Commands/SyncCommand.swift`) :

- `sync` répartit les modèles en boucles de 3 (`--concurrent-models`, 2 par défaut : 7 modèles / 2 = 3 par boucle).
  Ici : AROME HD, son quart d'heure et AROME 2,5 km ; ARPEGE Europe, les vagues et les courants ; la SST. Chaque boucle
  fait son tour, puis dort `--repeat-interval` minutes : deux tours sont séparés de l'intervalle plus la durée du tour.
- Pour chaque modèle, `sync` liste les dossiers du modèle sur le bucket, puis chaque variable demandée et `static`
  (pages de 1 000 fichiers).
- `--past-days 2` ne retient que les morceaux (`chunk_N.om`) qui couvrent les 2 derniers jours ou la prévision. Un
  morceau n'est téléchargé que s'il manque, si sa taille diffère ou si celui du bucket est plus récent. `meta.json`
  n'est comparé qu'à sa date, car la copie locale est réécrite avec `last_run_availability_time`.
- Un tour sans run neuf ne télécharge donc **aucun fichier** : `--past-days 2` ne retélécharge pas deux jours à chaque tour.

**Mesures du 18/12/2026.** Les listings sont refaits depuis Oracle avec les mêmes requêtes que `sync`. Les runs viennent
du journal du conteneur sur 48 h (Open-Meteo y écrit « MB » et « GB » pour des Mio et des Gio : convertis ici en Mo et Go).

| Modèle | Requêtes de liste par tour | Listé par tour | Runs en 48 h | Téléchargé par run |
|---|---:|---:|---:|---:|
| AROME HD | 13 | 0,87 Mo | 16 | 1,42 Go |
| AROME HD 15 min | 21 | 4,43 Mo | 46 | 0,41 Go |
| AROME 2,5 km | 16 | 1,15 Mo | 16 | 0,35 Go |
| ARPEGE Europe | 16 | 0,78 Mo | 8 | 0,46 Go |
| Vagues (MFWAM) | 14 | 0,40 Mo | 4 | 6,3 Go |
| Courants | 4 | 0,08 Mo | 2 | 1,69 Go |
| SST | 3 | 0,04 Mo | 2 | 0,18 Go |
| **Total** | **87** | **7,7 Mo** | | **79,7 Go en 48 h** |

- Un tour sans run neuf dure 1,0 s pour la SST et 7,2 s pour ARPEGE, les vagues et les courants (médianes sur 48 h).
  Un tour avec un run dure 28 s (médiane).
- Compteurs du conteneur (cgroup et interface réseau, toutes les 5 s) :
  - tour à vide de la SST (15 h 38 UTC) : 46 Ko reçus pour 35 Ko de listing, 13 ms de CPU, rien d'écrit sur le disque ;
  - tour d'AROME de 16 h 00 (run de 15 h d'AROME HD 15 min, 311 Mio) : 22 s, 335 Mo reçus, 2,05 s de CPU (12 % d'un
    cœur au plus sur 5 s), 326 Mo écrits, 1,37 Go de mémoire dont presque tout en cache de fichiers.
- Sur 48 h (VictoriaMetrics), le conteneur prend 0,2 % d'un cœur en moyenne et 15 % au plus sur une minute, sans être
  bridé. Sa mémoire propre est de 59 Mo (101 Mo au plus) : le reste de sa limite de 1,5 Go est du cache de fichiers. Aucun OOM.
  Il a reçu 295 Go en 7,5 jours (≈ 39 Go par jour), autant que les runs du journal.

**Coût du passage de 60 à 10 minutes.** Les runs téléchargés ne changent pas (≈ 40 Go par jour). Les listings passent
de 87 à 522 requêtes par heure, et de 0,19 à 1,1 Go par jour (≈ 1,4 Go sur le réseau, en-têtes compris, au rapport
mesuré sur le tour de la SST), soit 3 à 4 % du trafic. Chaque boucle fait six tours par heure au lieu d'un ; un tour à
vide dure de 1 à 7 s.

**Un conteneur, pas deux.** Isoler AROME HD et son quart d'heure dans un conteneur à 10 min, en laissant le reste à
60 min, économiserait 265 requêtes et 12 Mo de listings par heure (0,3 Go par jour). Mais ce conteneur de plus, avec sa
limite de 1,5 Go, porterait la somme des limites mémoire de la pile à 22,5 Go, au-delà du plafond de 22 Go
(`tests/test_deploy_config.py`). Et ARPEGE, AROME 2,5 km et la mer arriveraient toujours jusqu'à une heure en retard.

**Retour arrière** : remettre `--repeat-interval 60`, puis recréer ce seul conteneur
(`docker compose up -d --no-deps open-meteo-sync` dans `deploy/oracle`).

## Open-Meteo pour le monde entier (profil « monde »)

En plus de la France, la pile peut servir Open-Meteo pour le monde entier (prévisions, probabilités, qualité de l'air),
avec les mêmes données que l'API publique (seau `s3://openmeteo`, CC BY 4.0) et le même code (AGPLv3).

Mesuré le 22/11/2026 sur une VM Ampere A1 (4 OCPU, 24 Go) :

| | |
|---|---|
| Place sur le disque | ~83 Go le 22/11 (dont 10,5 Go de relief à 90 m), puis +3 à 4 Go par jour tant que les vieux morceaux restaient (voir « Ménage des vieux morceaux ») ; volume passé à 200 Go le 24/11/2026 |
| Synchro en continu | ½ cœur, ~500 Mo de RAM ; un passage d'ECMWF 9 km prend ~25 min (disque à ~50 Mo/s) |
| Débit de l'API | ~7 req/s à froid (lecture du disque), 790 à 840 req/s une fois en cache (4,5 Go de cache) |
| Qualité | 0,99 °C d'écart moyen à 49 aéroports (METAR), contre 0,97 °C pour l'API publique |

Mise en service :

1. Créer un volume de bloc de 200 Go (100 Go étaient pleins au bout de trois jours, avant le ménage des vieux morceaux), le monter (par ex. `/mnt/om-monde`, ligne `nofail` dans `/etc/fstab`).
   Jamais sur le disque de démarrage : le script refuse.
2. Fichiers fixes, que la synchro n'apporte pas (relief, grilles d'ICON) :
   ```bash
   OM_WORLD_DATA=/mnt/om-monde/data ./monde_fichiers_fixes.sh
   ```
3. Démarrer le profil :
   ```bash
   OM_WORLD_DATA=/mnt/om-monde/data COMPOSE_PROFILES=monde docker compose up -d
   ```
4. Le port 8081 ne doit être ouvert qu'au tunnel du client (même règle que 8080) ; l'interface publique reste fermée.

Les modèles servis sont dans les commandes de `open-meteo-world-sync` et de `open-meteo-world-sync-lourds` (ECMWF IFS
9 km et GFS 0,11°, les trois quarts du volume, synchronisés à part : deux téléchargements à la fois). Les variables ont été triées le
24/11/2026 par un essai champ par champ : une API d'essai, où la variable est masquée par un dossier vide, comparée à la
production sur les requêtes exactes de Vigie en 104 points. `lifted_index`, `uv_index_clear_sky`, le direct d'ECMWF et
le diffus de GFS 0,11° ne changeaient aucune valeur (≈ 5,7 Go) ; tout le reste changeait au moins un champ (code du
temps, rayonnement, température ressentie). Sans GFS 0,11°, l'UV et les températures max/min disparaissaient sur 83 %
des jours : il reste. ICON monde, UKMO monde et ARPEGE monde ont été
retirés : ils prenaient 35 Go sans changer l'écart mesuré. Sans ICON Europe et D2, l'écart montait en Allemagne et en
Suisse.

Le 27/11/2026, Vigie s'est mis à demander la durée d'ensoleillement de chaque jour et l'iso 0 (`freezing_level_height`) :

- **Ensoleillement** : Open-Meteo le calcule du rayonnement direct, lu tel quel pour ECMWF IFS et tiré du rayonnement
  global moins le diffus pour GFS 0,11°. Sans le direct d'ECMWF ni le diffus de GFS (retirés le 24/11, l'essai ne
  demandait pas l'ensoleillement), l'instance n'en donnait que sur l'échéance d'ICON Europe (5 jours) ou de HRRR
  (2 jours), et 0 heure sur 10 jours pour ECMWF et GFS 0,11° à Chamonix. Ils sont revenus dans `open-meteo-world-sync-lourds`
  (≈ 4,4 Go mesurés le 24/11).
- **Iso 0** : ajoutée à `open-meteo-world-sync`, pour GFS 0,25° (16 jours), ICON Europe et D2, HRRR et les autres modèles
  qui la donnent ; ni ECMWF IFS ni GFS 0,11° ne l'ont dans Open-Meteo, ni les modèles de Météo-France. Place estimée
  ≈ 1 Go (une variable de GFS 0,25° prend 0,2 à 0,5 Go ici).

Le 30/11/2026, deux trous vus dans Vigie en production :

- **Maximum et minimum du jour** : nuls à Londres et Oslo, et sur 76 points d'une grille de 3° en Europe (Royaume-Uni,
  Irlande, Scandinavie, Finlande, pays baltes), là où `best_match` prend ECMWF IFS 9 km. Open-Meteo tire le maximum et le
  minimum du jour de ce modèle de `temperature_2m_max` et `temperature_2m_min`, que la synchro ne demandait pas. Elles
  sont ajoutées à `open-meteo-world-sync-lourds` (≈ 2,4 Go chacune dans le bucket, ≈ 5 Go de plus à chaque run).
- **Pollens d'Europe** : nuls, l'API publique donne une valeur (0,0 hors saison). Les 6 pollens n'existent que dans CAMS
  Europe ; ils sont ajoutés à `open-meteo-world-sync` (quelques Mo).

Le même jour, deux modèles régionaux du bucket rejoignent `open-meteo-world-sync`. `best_match` (Open-Meteo 1.8.0) a une
branche par région, prise même quand son modèle manque : Oslo, Amsterdam et Londres suivaient ECMWF IFS 9 km seul.

| Modèle | Zone | Téléchargement estimé (listing du bucket) | Place gardée sur `/mnt/om-monde` |
|---|---|---|---|
| `metno_nordic_pp` | Norvège, Suède, Finlande, Danemark (au nord de 54,9° N), 1 km | ≈ 1 Go par run, un run par heure (≈ 25 Go par jour) | ≈ 1,0 Go, au plus ≈ 2,1 Go |
| `dwd_icon_d2_native_15min` | Europe centrale, pluie au quart d'heure | ≈ 0,2 Go par run, toutes les 3 h (≈ 1,6 à 1,9 Go par jour) | ≈ 0,4 Go, au plus ≈ 0,8 Go |

**Le quart d'heure d'ICON-D2 se nomme en grille native.** La synchro demandait `dwd_icon_d2_15min`, dont le bucket ne
publie plus rien depuis le 30/11/2026 (remplacé par `dwd_icon_d2_native_15min`). L'API répondait encore, avec la pluie
de chaque heure coupée en quatre : constaté le 25/12/2026, 100 % des heures pluvieuses de 12 points d'Allemagne et des
Alpes avaient leurs quatre quarts identiques. `sync` ajoute de lui-même l'horaire natif de `dwd_icon_d2` et
`dwd_icon_eu`, pas le quart d'heure : il faut le demander par son nom. La variable `convective_inhibition` n'y est plus
publiée (arrêtée le 06/10/2026) ; l'horaire natif la garde.

**Ce que ce nom ne répare pas.** Entre 49,35 et 53,79° N et entre 2,19 et 7,66° E, `best_match` prend la branche KNMI
d'Open-Meteo, qui ne lit aucun quart d'heure : la pluie y reste coupée en quatre (mesuré le 25/12/2026, alors que
`models=icon_d2` est juste au même endroit). Vigie demande `icon_d2` par son nom aux Pays-Bas et lit PIAF en France ;
reste l'Allemagne au nord de 51,5° N dans cette bande.

Pour vérifier après une mise en ligne, regrouper les valeurs par heure pleine (hh:15, hh:30, hh:45, (hh+1):00) : les
grouper à partir de l'heure de la demande masque le défaut. Quelques heures gardent quatre quarts égaux, pluie
régulière arrondie à 0,1 mm (19 sur 198 à l'essai).

**Mesure avant de copier.** Écart absolu moyen de la température à J0, contre les METAR (IEM), du 09/11 au 30/11/2026, avec
l'API Previous Runs d'Open-Meteo. `best_match` rend aujourd'hui ECMWF IFS dans ces zones ; le `best_match` public y rend
exactement MET Nordic ou KNMI 2 km.

| Aéroport | IFS (aujourd'hui) | MET Nordic | KNMI 2 km | ICON-D2 |
|---|---|---|---|---|
| Oslo | 0,88 | **0,50** | | |
| Copenhague | 0,62 | **0,42** | | 0,52 |
| Helsinki | 0,60 | **0,38** | | |
| Stockholm | **1,17** | 1,44 | | |
| Schiphol | 0,85 | | 1,32 | **0,58** |
| Bruxelles | 0,64 | | 0,72 | **0,51** |
| Rotterdam | 0,82 | | 0,86 | **0,64** |
| Eindhoven | 0,87 | | 1,10 | **0,62** |
| Groningue | 1,03 | | 0,92 | **0,63** |

MET Nordic est copié : 0,69 contre 0,82 de moyenne. **KNMI 2 km ne l'est pas** : 0,98 contre 0,84 pour IFS. Sa branche
place IFS devant ICON-D2, alors qu'ICON-D2 est le meilleur partout dans cette zone.

**Place gardée.**
- Un run réécrit les mêmes morceaux (`chunk_N.om`) : le volume téléchargé chaque jour ne s'ajoute pas sur le disque.
- Le chiffre bas correspond aux morceaux des 2 derniers jours et de la prévision.
- Le chiffre haut ajoute les morceaux remplacés que `om_menage_morceaux.sh` garde 3 jours.
- Mesure du 30/11 sur les modèles déjà copiés, contre l'estimation : DMI 3,4 Go contre 3,6 ; KNMI Europe 0,46 contre 0,5 ; ICON-CH1 0,62 contre 0,6.
- Les deux modèles ajoutent donc environ 1,4 Go, au plus environ 2,9 Go, sur le disque du monde (197 Go, 115 Go libres le 30/11). Le disque de démarrage (`/`, 96 Go) n'est pas touché.

**ICON-CH1 et KNMI Europe**, copiés aujourd'hui, ne sont lus ni par `best_match` ni par le code de Vigie. Les arrêter
rendrait ≈ 1,1 Go de disque (0,62 + 0,46 Go mesurés) et ≈ 8,6 Go par jour de téléchargement (3,1 + 5,5, estimés). Ils
restent jusqu'au bilan du banc qui compare peut-être ICON-CH1.

L'estimateur donne 54 Go par run pour ECMWF IFS, mesuré à 44-46 Go avant l'ajout du maximum et du minimum : il surestime
un peu. Laissés de côté : KNMI 2 km (mesure ci-dessus), ICON-CH2 et ICON-2I (`best_match` ne les lit pas), UKMO 2 km
(licence CC BY-SA ; sa branche lit aussi le global à 10 km, ≈ 52 Go par jour ; il fait 0,69 à Rotterdam contre 0,82 pour
IFS), HRRR au quart d'heure et NBM aux États-Unis (≈ 74 et 148 Go par jour).

Le 25/12/2026, `open-meteo-world-sync-pluie` copie la **pluie et la température** de deux modèles de plus, pour deux calculs
que Vigie fait en silence, sans les afficher : la chance de pluie à six modèles (`VIGIE_RAIN_SIX_SHADOW` de vigie-api, ADR 0122)
et la température en moyenne de sept (`VIGIE_TEMPERATURE_MEAN_SHADOW`, ADR 0124) :
`ecmwf_aifs025_single`, l'IA du Centre européen (CC BY 4.0), et `cmc_gem_gdps_15km`, le modèle canadien, servi sous le nom
`gem_global` (licence d'Environnement et Changement climatique Canada).

- **À part**, parce que `sync` demande les mêmes variables à tous ses modèles : à côté des autres, ces deux-là
  recevraient toute la liste.
- **La météo servie n'en dépend pas** : `best_match` d'Open-Meteo 1.8.0 ne lit aucun des deux, dans aucune région (lu dans
  `ForecastapiController.swift`), et aucune route de Vigie ne les demande.
- **Première copie** des deux variables, mesurée hors du serveur sur la même image (arm64, un cœur, limite de 512 Mo) : 0,95 Go
  en 6 s, 112 Mo de mémoire hors cache disque. La température compte pour 39 Mo (AIFS) et 675 Mo (GEM).
- **Ensuite**, estimé d'après la taille des morceaux : la pluie 0,3 à 0,8 Go par jour, la température 0,7 à 1,5 Go (AIFS a quatre
  runs par jour, GEM deux). Sur le disque du monde : 0,5 Go pour la pluie, 0,7 à 1,1 Go pour la température.
- **Le relief d'AIFS** est dans le dossier d'un autre modèle, `ecmwf_ifs025/static/HSURF.om` (0,4 Mo ; `domainRegistryStatic`
  d'`EcmwfDomain.swift`), que la synchro n'apporte pas : relancer `monde_fichiers_fixes.sh`. Sans lui, la température d'AIFS reste
  celle de sa maille, alors que la réponse porte l'altitude demandée. Essai du 25/12/2026 sur 279 stations de France : 0,6 °C
  d'écart moyen, 2,1 °C sur les 41 au-dessus de 800 m, 11,5 °C au plus. L'API le lit sans redémarrer (10 s à l'essai), et
  `best_match` répond pareil avec et sans lui (17 lieux, dont le Royaume-Uni et les Pays-Bas, dont la branche lit ce modèle).
- **Ce relief change aussi un peu la pluie d'AIFS**, déjà gardée en silence (ADR 0122) : avec lui, Open-Meteo choisit la maille
  d'après l'altitude demandée. 6 stations sur 279, toutes sur la côte, passent d'une maille en mer à une maille à terre (règle de
  `Gridable.swift` rejouée sur le vrai relief). Noter la date de pose, pour en tenir compte au moment de juger.
- **Pour l'arrêter** : `docker compose stop open-meteo-world-sync-pluie`. Les calculs de Vigie continuent avec les autres
  modèles. La veille de la synchro tombe au bout de 48 h : pour un arrêt durable, retirer aussi le conteneur du fichier de
  composition et de `CONTENEURS` (`om_verifier_synchro.py`), et réinstaller le script.

**Le modèle mondial britannique est dans les données de la France**, pas du monde. `open-meteo-sync-ukmo` y copie la température
seule d'`ukmo_global_deterministic_10km` (Met Office, CC BY-SA), pour la même moyenne de sept modèles.

- **Pourquoi là** : au Royaume-Uni et en Irlande, `best_match` d'Open-Meteo 1.8.0 fait passer ce modèle avant ECMWF
  (`ForecastapiController.swift`). Copié à côté des autres, il changerait la météo que Vigie y affiche : 0,9 à 1,5 °C d'écart
  moyen à Londres, Dublin, Cardiff et Édimbourg (essai du 25/12/2026). Personne ne demande `best_match` à l'instance France : la
  passerelle nomme ses modèles ou passe par `/v1/meteofrance`, et les deux répondent pareil avec et sans lui (5 lieux). La mer
  (`/v1/marine`) est demandée sans nom de modèle, mais la liste où Open-Meteo choisit alors n'a que des modèles de mer.
- **Pour le lire** : par la passerelle, `/v1/forecast?models=ukmo_global_deterministic_10km`. L'instance du monde ne l'a pas.
- **Première copie** (même banc) : 0,95 Go en 8 s, sous une limite de 256 Mo, dont 98 Mo hors cache disque.
- **Ensuite**, estimé d'après la taille des morceaux : 0,4 à 0,95 Go par passage, quatre fois par jour, soit 1,8 à 3,8 Go par
  jour ; 1 à 1,5 Go sur le disque de démarrage, où est le volume de la France.
- Il ne démarre qu'avec le profil `monde`. **Pour l'arrêter** : comme au-dessus, avec `open-meteo-sync-ukmo`.

Pour vérifier chacune de ces trois températures, demander un lieu de plaine (Paris) à deux altitudes, `elevation=100` puis `1100` :
6,5 °C d'écart. En montagne, l'API peut choisir une autre maille selon l'altitude : l'écart n'y est plus exact.

## Ménage des vieux morceaux d'Open-Meteo (France et monde)

Open-Meteo range chaque variable en morceaux de quelques jours (`chunk_N.om`). La synchro (`sync --past-days 2`) écrit
les nouveaux morceaux mais ne retire jamais les anciens : le 24/11/2026, 14 Go des 24 Go de la France et 2,5 Go du monde
n'étaient plus lus par personne, et le volume du monde grossissait de 3 à 4 Go par jour.

`om_menage_morceaux.sh` retire, dans chaque dossier de variable, les morceaux qu'un morceau plus récent a remplacés et que
la synchro n'a pas réécrits depuis 3 jours (`OM_MENAGE_JOURS`). Le dernier morceau d'une variable et les fichiers fixes
(`static/`, relief) ne sont jamais touchés. Un client ne demande que les 24 dernières heures (`past_hours=24` dans Vigie),
loin des 3 jours. L'API garde un fichier retiré ouvert jusqu'à 10 minutes après son dernier accès : la place revient
ensuite (constaté le 24/11/2026).

```bash
sudo install -m 0755 om_menage_morceaux.sh /usr/local/sbin/
sudo install -m 0644 om-menage-morceaux.service om-menage-morceaux.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now om-menage-morceaux.timer   # chaque jour à 05 h 20
sudo om_menage_morceaux.sh --a-blanc /var/lib/docker/volumes/oracle_open_meteo_data/_data /mnt/om-monde/data
journalctl -u om-menage-morceaux.service                                               # ce qui a été retiré
```

## Préchauffage d'Open-Meteo (France et ECMWF monde)

La synchro écrit les fichiers dans son propre conteneur (limite 1,5 Go) : leur cache s'en va vite, et le premier point
demandé ensuite lit le disque (~50 Mo/s). Le 24/11/2026, 11 % des données de la France seulement étaient en mémoire, et
40 points neufs répondaient en 293 ms de médiane (722 ms au 9e décile).

`om_prechauffer.sh` lit, à priorité basse (`nice -n 10`, `ionice -c 2 -n 7`), directement dans chaque conteneur API :
- **France (`open-meteo-api`, cgroup 6 Go)** : morceaux réécrits depuis 48 heures d'AROME HD, ses quarts d'heure, AROME 2,5 km et ARPEGE (~3,9 Go mesurés le 05/12/2026). Premier passage : 55 s ; ensuite moins d'une seconde. Après : 40 points neufs en 8 ms de médiane (9 ms au 9e décile). La mer (MFWAM) répondait déjà en 2,5 ms à froid et n'est pas préchauffée.
- **Monde (`open-meteo-world`, cgroup 9 Go, si le profil `monde` tourne)** : variables cœur d'`ecmwf_ifs` (`temperature_2m`, `temperature_2m_max`, `temperature_2m_min`, `precipitation`, `showers`, `snowfall_water_equivalent`, `pressure_msl`, ~5,1 Go mesurés sur 24,9 Go au total), triées par récence et plafonnées à `OM_PRECHAUFFE_ECMWF_MAX_GO` (5,5 Go par défaut) pour préserver la marge mémoire du cgroup.

La somme des limites mémoire des 8 conteneurs de `deploy/oracle/docker-compose.yml` est de **21,75 Go** (plafond : 22 Go sur les 24 Go d'Oracle), les synchros sont plafonnées à `1.0` CPU chacune, et l'image Open-Meteo est épinglée par digest (`OPEN_METEO_IMAGE`). `posix_fadvise(WILLNEED)` ne chargeait qu'un tiers des fichiers : ils sont vraiment lus.

```bash
sudo install -m 0755 om_prechauffer.sh /usr/local/sbin/
sudo install -m 0644 om-prechauffer.service om-prechauffer.timer /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now om-prechauffer.timer   # toutes les 15 minutes
journalctl -u om-prechauffer.service                                               # « open-meteo-api : N morceaux... »
```

## Veille de la synchro d'Open-Meteo

Le quart d'heure allemand n'a plus été publié à partir du 30/11/2026 et rien ne l'a signalé avant le 25/12 : l'API
répondait toujours, avec une autre donnée à la place. `om_verifier_synchro.py` regarde donc, à 8 h, 14 h et 20 h, la date du
fichier le plus récent de chaque variable que les cinq synchros demandent et qui est déjà arrivée un jour sur le disque
(le dossier du modèle et son dossier `_native`). Plus vieille que 48 h : la sonde « Oracle / Synchro Open-Meteo » de
Gatus (dans vigie-web) tombe et le détail est dans le journal. Un conteneur de synchro absent est signalé aussi. Le 25/12/2026, tout ce qui arrive datait de moins de 4 h ;
seuls les dossiers d'avant le 30/11 (`dwd_icon_d2`, `dwd_icon_eu`, sans leur `_native`) étaient figés.

Une variable jamais reçue n'est pas suivie : beaucoup sont calculées par l'API (vitesse et direction du vent, température
ressentie) ou absentes d'un modèle. Ce qui s'est arrêté à la source sans effet sur Vigie est dans la liste `ARRETEES` du
script, avec la raison.

**Le brouillard d'ICON ne vient pas de la visibilité.** DWD ne publie plus `visibility` d'ICON sur les grilles natives
(ICON-D2 arrêtée le 06/10/2026). Le code du temps d'ICON est celui du service allemand, brouillard compris : mesuré le
25/12/2026, `models=icon_d2` sert des codes 45 alors que 100 % des heures n'ont pas de visibilité. `visibility` reste dans
les listes pour les modèles dont Open-Meteo calcule le code du temps (GFS, HRRR, ECMWF, DMI, KNMI).

```bash
sudo install -m 0755 om_verifier_synchro.py /usr/local/sbin/
sudo install -m 0644 om-verifier-synchro.service om-verifier-synchro.timer /etc/systemd/system/
sudo systemctl daemon-reload
sudo python3 -I /usr/local/sbin/om_verifier_synchro.py               # à la main : affiche, ne pousse rien à Gatus
sudo systemctl enable --now om-verifier-synchro.timer                # à 8 h, 14 h et 20 h
journalctl -u om-verifier-synchro.service
```

La sonde Gatus doit exister avant d'activer la minuterie (sinon la poussée échoue).
