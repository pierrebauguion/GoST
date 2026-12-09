# Exemples GoST

Chaque dossier est un programme autonome, à lancer depuis la racine du dépôt :

| Exemple | Commande | Ce qu'il montre |
|---|---|---|
| `production` | `go run ./examples/production` | Modèle en nombres entiers construit avec l'API (`AddVar`, `AddConstr`, `SetObjective`) |
| `mpsfile` | `go run ./examples/mpsfile [fichier.mps.gz] [limite]` | Lecture d'un fichier MPS et journal du solveur |
| `mipstart` | `go run ./examples/mipstart` | Solution de départ (MIP start) sur une localisation d'entrepôts avec capacités : départ glouton complet (accepté), partiel (complété), irréalisable (réparé au plus proche) |
| `knapsack2d` | `go run ./examples/knapsack2d [n] [graine]` | Sac à dos 0-1 bidimensionnel (multidimensionnel, d = 2 : temps et volume), choix des pick lists d'une vague : glouton, borne LP (2 variables fractionnaires au plus), branch-and-cut avec MIP start, vérification exacte par programmation dynamique sur (temps, volume) ; affichage du modèle (`Summary`, format LP) et rapports de solution (`Report`, prix duaux de la minute et du litre) |
| `knapsackkd` | `go run ./examples/knapsackkd [n] [k] [graine] [α]` ou `… sweep [n] [graine]` | Sac à dos 0-1 à k dimensions (MKP), instances au générateur de Chu–Beasley (OR-Library) : relaxation LP (au plus k fractionnaires, prix duaux des k ressources), glouton sur la contrainte de substitution (Pirkul), branch-and-cut avec MIP start et optimalité exacte, vérification par un branch-and-bound indépendant borné par le sac à dos de substitution ; `sweep` : effet de k = 1…30 sur l'écart LP et l'arbre |
| `assignment` | `go run ./examples/assignment [n] [graine] [full]` | Affectation de bacs aux produits : traitement x^p (débit F^p, gain C_x^p > 0), nombre de bacs y^p (coût C_y^p < 0, volume V^bin), choix « one-hot » z^p_i, score de configuration S^p_i ≤ 0. Par défaut, modèle simplifié exact : coût des bacs absorbé par z, x et y éliminés ⇒ sac à dos à choix multiples à 2 contraintes ; `full` résout le modèle tel qu'écrit ; vérification exacte par programmation dynamique sur (débit, bacs) |
| `binpacking` | `go run ./examples/binpacking` | Bin packing (mise en lots de base) : formulation d'affectation, bris de symétrie, borne L1 et heuristique FFD comparées à l'optimum |
| `lotsizing` | `go run ./examples/lotsizing` | Lot sizing multi-produits à capacité (CLSP) : taille des lots de production, inégalités (l,S) de Barany–Van Roy–Wolsey en coupes utilisateur |
| `batchscheduling` | `go run ./examples/batchscheduling` | Machine à traitement par lots (four de déverminage) : formulation naïve vs formulation « par représentant » (sans symétrie), heuristique FFLPT |
| `orderbatching` | `go run ./examples/orderbatching` | Regroupement de commandes en tournées de préparation (entrepôt, politique « return ») : comparaison avec FCFS et l'heuristique « seed » |
| `jobshop` | `go run ./examples/jobshop` | Job shop ft06 de Fisher–Thompson (optimum connu 55) : modèle disjonctif big-M, diagramme de Gantt texte |
| `graphcoloring` | `go run ./examples/graphcoloring [hard]` | Coloration de graphes DIMACS (Mycielski, reines) : heuristique DSatur, contraintes d'arêtes vs de cliques |
| `lazy` | `go run ./examples/lazy` | Contrainte paresseuse (`Params.LazyConstraints`) ajoutée seulement quand une solution candidate la viole |
| `cuttingstock` | `go run ./examples/cuttingstock` | Génération de colonnes (`Params.Pricing`, `AddVarWithColumn`, duals) : relaxation LP puis solution entière en price-and-branch |
| `concurrentflow` | `go run ./examples/concurrentflow` | Flot concurrent maximum en formulation chemins : génération de colonnes par plus courts chemins sur les duals des capacités, décomposition du flot par chemin, vérification par la formulation arcs |
| `steinertsp` | `go run ./examples/steinertsp` | TSP de Steiner sur un graphe orienté non complet : seul un sous-ensemble de nœuds est obligatoire, passages multiples autorisés (variables entières), connexité en contraintes paresseuses + coupes par flot maximum, marche eulérienne, vérification par plus courts chemins + Held–Karp |
| `steinertsp` | `go run ./examples/steinertsp evreux-all` | Entrepôt d'Evreux entier : grille 0,5 m (racks en obstacles, allées à sens unique, parcours complet obligatoire), distances par Dijkstra, puis pour chaque pick list d'une semaine (`data/`) comparaison tournée enregistrée / tournée optimale (Held–Karp jusqu'à 15 allées, sinon ATSP en MIP GoST avec sous-tours lazy + coupes et MIP start) ; résultats dans `examples/steinertsp/output/` (CSV et page HTML animée) |
| `tsp` | `go run ./examples/tsp [n]` | Voyageur de commerce : sous-tours en contraintes paresseuses + coupes utilisateur (`Params.UserCuts`) |

Les tests automatiques correspondants sont dans `tests/mip/callbacks_test.go` (`TestColumnGenerationCuttingStock`, `TestLazySubtourTSP`, `TestLazyTSPLarger`, `TestLPDualsAndRowGeneration`).
