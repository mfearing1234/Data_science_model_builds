# Operations optimization: linear and mixed-integer programming

These notebooks formulate three business decisions as linear programs (LP) or mixed-integer linear programs (MILP), and solve them with [PuLP](https://coin-or.github.io/pulp/) and the open-source CBC solver. Each one follows the same steps: state the problem, define the decision variables, write the objective and constraints, solve, and interpret the result for the business.

## 1. Multi-echelon supply chain network (`Multi_echelon_supplychain.ipynb`)

A company ships product from 2 plants through 3 distribution centers (DCs) to 4 customers. Plants cannot ship directly to customers. The goal is to meet demand at minimum shipping cost.

- Decision variables: units shipped on every plant-to-DC and DC-to-customer lane (continuous)
- Constraints: plant capacity (150 and 200 units), DC throughput capacity (150, 130 and 120 units), flow conservation at each DC, and customer demand (290 units in total)
- Implementation: a reusable `supplychain_optimization_model` class takes the network as input, so the same code solves a network of any size

Result: the optimal plan meets all 290 units of demand for a total shipping cost of $2,230.

## 2. Production planning (`Production_planning.ipynb`)

A factory makes product A ($40 profit per unit) and product B ($30 profit per unit) with limited labor and raw material, and demand for A is capped. The goal is to maximize profit.

- Decision variables: integer units of each product
- Constraints: 100 labor hours, 180 lbs of raw material, at most 40 units of A

Result: the optimal plan is 90 units of B and none of A, for $2,700 profit. A earns more per unit, but B earns more per pound of raw material ($15 against $13.33). Raw material is the binding constraint (all 180 lbs are used, with 10 labor hours spare), so the plan shifts entirely to B. Unit profit alone would have pointed to the wrong product mix.

## 3. Cinema showtimes and revenue (`Movie_Revenue_and_Showtimes.ipynb`)

A cinema decides how many showtimes to schedule for each of five films, and how many tickets to sell, to maximize net revenue.

- Decision variables: integer showtimes and tickets sold per film
- Constraints: demand limits, 250 seats per showtime, at least one showing per film, total screen availability and total running time per day

Result: the optimal schedule earns $20,993 in net revenue. Every film gets one showing, and the spare capacity goes to the highest-priced, highest-demand film (Sci-Fi Odyssey, 3 showtimes).

## Reproduce

```bash
pip install -r ../requirements.txt
jupyter notebook
```
