# `rain-model.npz` : pluie au sol maintenant, chances de pluie de 0 à 90 min

Notice du modèle lu par `app/rain_model.py`. Appris et noté le 22/12/2026, hors du serveur. **En ombre : rien n'en est servi.**

## Ce qu'il calcule

| Question | Répond « oui » quand le pluviomètre mesure au moins 0,2 mm | Arbres |
| :--- | :--- | ---: |
| `now` | de 18 min avant l'image à 12 min après | 99 |
| `0-30`, `30-60`, `60-90` | dans la demi-heure nommée, après l'image | 88, 142, 140 |

Arbres de décision boostés (scikit-learn, `HistGradientBoostingClassifier`), recopiés en tableaux et lus par NumPy : même probabilité
que l'original à 2 dix-millionièmes près sur 36 277 cas. Les 52 entrées viennent des images radar de t à t-15 min, de l'heure et du jour de l'année.
Ni la position ni le nom de la station n'en font partie.

## Ce que l'ombre range

`rain-shadow/<jour>/<fin du cumul, époque UTC>.npz`, une ligne par pluviomètre :

- `station` : son numéro Météo-France ; `seen` : tout le chemin de la pluie est couvert par le radar. **Écarter les lignes où `seen` est
  faux** : leur probabilité est calculée avec des trous.
- `chances` : quatre octets, dans l'ordre `now`, `0-30`, `30-60`, `60-90` ; diviser par 200 pour avoir la probabilité.
- `rule` : la règle « il pleut » de vigie-api sur la même image ; `computed_at` et `seconds` : quand, et en combien de temps.

`rain-shadow/latest.npz`, réécrit à chaque image et rendu par `GET /v1/rain-model/inputs` : `epoch`, `station`, `lat`, `lon`, `inputs` (les
52 entrées de chaque pluviomètre, dans l'ordre de l'apprentissage), `seen` et `change` : aucune probabilité. L'ordre des entrées est un contrat avec
vigie-api : le changer demande un autre apprentissage des deux côtés.

`change` (12 nombres par pluviomètre) dit si les averses qui viennent ont grossi ou faibli en 10 min. Les arbres d'ici ne s'en servent pas : ils sont là
pour vigie-api, qui essaie un calcul de plus, lui aussi en ombre. Pour chacun des quatre endroits de `CHANGE_STEPS` (le point, puis l'endroit d'où
vient la pluie 15, 45 et 75 min avant de l'atteindre, en ligne droite), trois écarts entre t et t-10 en suivant l'averse, sur `log(1 + mm/h)` : pluie
floutée à 2 km, à 5,5 km, puis la plus forte à 5 km. Le deuxième nombre redonne la 43e entrée. Hors de la carte et là où le radar ne
mesure pas, la pluie vaut 0, comme à l'apprentissage ; `seen` suit le chemin courbe des 52 entrées, pas cette ligne droite. Un fichier écrit par une version plus ancienne n'a pas `change`.

## Données

- **Radar** : lame d'eau de Météo-France, 5 min, 1 km, 2020 à 2024 (Licence Ouverte 2.0), lue le 22/12/2026 dans la copie de MLCast,
  jeu `FR-MF-prate` v0.1.0 ([MLCast](https://github.com/mlcast-community), [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)),
  ramenée ici à des entrées de modèle.
- **Pluviomètres** : mesures de 6 min de Météo-France, [data.gouv.fr](https://www.data.gouv.fr/), fichiers 2020-2024 et liste des stations
  lus le 22/12/2026 (Licence Ouverte 2.0).
- **Apprentissage** : journées de 2020 et 2021, arrêt des arbres sur 2022. `now` et `0-30` : 24 journées pluvieuses (et 12 pour
  l'arrêt). `30-60` et `60-90` : 72 journées sèches, moyennes et pluvieuses à parts égales (et 36).
- **Test** : 72 journées de 2023 et 2024 tirées au sort, sèches, moyennes et pluvieuses à parts égales. Les notes ci-dessous sont celles
  de la première ouverture, après l'écriture des règles : environ 981 000 cas par question, de la pluie dans 7,2 % d'entre eux.
  Ces journées ont servi depuis à essayer un autre modèle : elles ne sont plus neuves.
- `rain-gauges.npz` : numéro et position des 1 724 pluviomètres publics de Météo-France où l'ombre calcule.

## Notes sur le test

- **`now`, seuil 0,421** (fixé sur 2022) : 22,4 % de fausses alertes contre 33,0 % pour la règle « il pleut » de vigie-api refaite sur
  ces images à 1 km, sans sa clause PIAF ; écart -10,6 points [-12,4 ; -9,0]. Détection 65,5 % contre 66,4 % : -0,9 point [-2,9 ; +0,9].
- **Chances de pluie** : quand elles annoncent 75 %, il pleut 72 à 75 fois sur 100. Gain sur la fréquence moyenne (score de Brier) :
  0,551 / 0,465 / 0,389, contre 0,535 / 0,436 / 0,352 pour une simple courbe tirée du radar déplacé et flouté.
- **Stations jamais vues** : la recette à 72 journées, apprise sans la moitié des stations, fait aussi bien sur elles (écart de -0,001 à
  +0,001). Pas refait pour `now` et `0-30`, appris sur les 24 journées pluvieuses.

## Limites

- Les jours secs, environ un tiers seulement des petites pluies est détecté, comme avec la règle d'aujourd'hui.
- « Pluie » veut dire 0,2 mm au pluviomètre : une bruine plus faible compte comme du temps sec.
- Jamais comparé à PIAF, absent des archives. L'ombre sert à cela, et à noter le modèle avec les vrais retards du radar.
- Métropole et Corse seulement. Images à 1 km au pas de 0,12 mm/h : une autre entrée demande un autre apprentissage.
