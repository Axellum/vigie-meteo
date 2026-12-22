# `rain-model.npz` : pluie au sol maintenant, chances de pluie de 0 à 90 min

Notice du modèle lu par `app/rain_model.py`. Appris et noté le 22/12/2026, hors du serveur. **En ombre : rien n'en est servi.**

## Ce qu'il calcule

| Question | Répond « oui » quand le pluviomètre mesure au moins 0,2 mm | Arbres |
| :--- | :--- | ---: |
| `now` | de 18 min avant l'image à 12 min après | 99 |
| `0-30`, `30-60`, `60-90` | dans la demi-heure nommée, après l'image | 88, 142, 140 |

Arbres de décision boostés (scikit-learn, `HistGradientBoostingClassifier`), recopiés en tableaux et lus par NumPy : même probabilité
que l'original à 2 dix-millionièmes près sur 36 277 cas. Les 52 entrées viennent des images radar de t à t-15 min, de l'heure et du mois.
Ni la position ni le nom de la station n'en font partie.

## Données

- **Radar** : lame d'eau de Météo-France, 5 min, 1 km, 2020 à 2024 (Licence Ouverte 2.0), lue dans la copie de MLCast (CC-BY-4.0).
- **Pluviomètres** : mesures de 6 min de Météo-France, data.gouv.fr (Licence Ouverte 2.0).
- **Apprentissage** : journées de 2020 et 2021, arrêt des arbres sur 2022. `now` et `0-30` : 24 journées pluvieuses (et 12 pour
  l'arrêt). `30-60` et `60-90` : 72 journées sèches, moyennes et pluvieuses à parts égales (et 36).
- **Test** : 72 journées de 2023 et 2024 tirées au sort, sèches, moyennes et pluvieuses à parts égales, ouvertes une seule fois après
  l'écriture des règles ; environ 981 000 cas par question, de la pluie dans 7,2 % d'entre eux.
- `rain-gauges.npz` : numéro et position des 1 724 pluviomètres publics de Météo-France où l'ombre calcule.

## Notes sur le test

- **`now`, seuil 0,421** (fixé sur 2022) : 22,4 % de fausses alertes contre 33,0 % pour la règle « il pleut » de vigie-api refaite sur
  ces images à 1 km, sans sa clause PIAF ; écart -10,6 points [-12,4 ; -9,0]. Détection 65,5 % contre 66,4 % : -0,9 point [-2,9 ; +0,9].
- **Chances de pluie** : quand elles annoncent 75 %, il pleut 72 à 75 fois sur 100. Gain sur la fréquence moyenne (score de Brier) :
  0,551 / 0,465 / 0,389, contre 0,535 / 0,436 / 0,352 pour une simple courbe tirée du radar déplacé et flouté.
- **Stations jamais vues** : appris sans la moitié des stations, le modèle fait aussi bien sur elles (écart de -0,001 à +0,001).

## Limites

- Les jours secs, environ un tiers seulement des petites pluies est détecté, comme avec la règle d'aujourd'hui.
- « Pluie » veut dire 0,2 mm au pluviomètre : une bruine plus faible compte comme du temps sec.
- Jamais comparé à PIAF, absent des archives. L'ombre sert à cela, et à noter le modèle avec les vrais retards du radar.
- Métropole et Corse seulement. Images à 1 km au pas de 0,12 mm/h : une autre entrée demande un autre apprentissage.
