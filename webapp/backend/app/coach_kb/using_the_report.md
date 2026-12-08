# Reading the analysis

- Times are positions in the original video; click a time to play from that moment.
- Confidence is the model's probability for the tactic. Coordinated Attack and Coordinated Defense calls above 50% were right about 85% of the time on videos the model never saw. Delayed Support and Spacing Breakdown are less reliable (about 1 in 4) and should be checked by eye.
- Players are named by shirt number (Player #19), read from the back of the shirt. T<n> means the number could not be read and the tracker number is shown instead. The player_actions report lists every action of our players with time and shirt number.
- Impact: +1 when a player drives an attack, +0.5 for each defence they were part of, -1 for a late reaction or a spacing error, -0.5 when out of step in a defence; shown per minute on court.
- Distance and speed come from court positions in metres; short tracking glitches are ignored.
