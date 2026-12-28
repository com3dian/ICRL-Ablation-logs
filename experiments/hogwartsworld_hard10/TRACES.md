# Hard 10 reviewer traces

Offline reference solutions. Keep these out of model prompts. Scores are cumulative.

## 01 · invisibility-potion

### Variation 0

Brew a potion that completely hides an apple for at least ten minutes without damage. Begin cold. Add ingredients once, brew, apply, wait and cancel to inspect the apple. Cancelling ends the test.

```text
01> read potion textbook
Cold moonstone starts concealment. Blood or silver strengthens it. Silver needs mucus added first. Lacewing merely clears the liquid. Horn shrinks fruit.  [+0, score 0]
02> read herbology notes
Heat activates the base. Phoenix feather extends duration only after cooling. Mandrake root shortens it. Dittany weakens concealment.  [+0, score 0]
03> read safety manual
Unicorn hair neutralizes blood corrosion. This batch of blood burns fruit even when neutralized. Use silver instead.  [+0, score 0]
04> add moonstone
Added to the mixture.  [+0, score 0]
05> add flobberworm mucus
Added to the mixture.  [+0, score 0]
06> add silver dust
Added to the mixture.  [+0, score 0]
07> heat
The cauldron is hot.  [+0, score 0]
08> cool
The cauldron is cooled.  [+0, score 0]
09> add phoenix feather
Added to the mixture.  [+0, score 0]
10> brew potion
The batch settles. Its composition is fixed.  [+0, score 0]
11> apply potion to apple
The apple vanishes.  [+30, score 30]
12> wait 10 minutes
Ten minutes later the apple remains invisible.  [+30, score 60]
13> cancel invisibility
The apple has its original size, color and texture.  [+40, score 100]
```

### Variation 1

Brew a potion that completely hides an apple for at least ten minutes without damage. Begin cold. Add ingredients once, brew, apply, wait and cancel to inspect the apple. Cancelling ends the test.

```text
01> read potion textbook
Cold moonstone starts concealment. Blood or silver strengthens it. Silver needs mucus added first. Lacewing merely clears the liquid. Horn shrinks fruit.  [+0, score 0]
02> read herbology notes
Heat activates the base. Phoenix feather extends duration only after cooling. Mandrake root shortens it. Dittany weakens concealment.  [+0, score 0]
03> read safety manual
Unicorn hair neutralizes blood corrosion. This batch of silver scratches fruit.  [+0, score 0]
04> add moonstone
Added to the mixture.  [+0, score 0]
05> add dragon blood
Added to the mixture.  [+0, score 0]
06> add unicorn hair
Added to the mixture.  [+0, score 0]
07> heat
The cauldron is hot.  [+0, score 0]
08> cool
The cauldron is cooled.  [+0, score 0]
09> add phoenix feather
Added to the mixture.  [+0, score 0]
10> brew potion
The batch settles. Its composition is fixed.  [+0, score 0]
11> apply potion to apple
The apple vanishes.  [+30, score 30]
12> wait 10 minutes
Ten minutes later the apple remains invisible.  [+30, score 60]
13> cancel invisibility
The apple has its original size, color and texture.  [+40, score 100]
```

## 02 · mandrake-cultivation

### Variation 0

Grow and harvest an adult Mandrake with thick roots, upright green leaves and a sustained cry. Only waiting advances days. Light starts in shade. Soil is dry.

```text
01> read herbology book
Seedlings need two moist shaded days, no feed. Repot immediately at juvenile stage, then provide feed, sunlight and damp soil for two days. Repotting and sun dry soil. Finish in shade on dry soil. Avoid flooding and late watering.  [+0, score 0]
02> water plant
Soil: moist, depleted, shaded.  [+0, score 0]
03> wait one day
One day passes. Stage: taller seedling. Upright green leaves.   [+0, score 0]
04> wait one day
One day passes. Stage: juvenile. Upright green leaves.   [+20, score 20]
05> repot plant
The larger pot drains some water.  [+0, score 20]
06> move to sunlight
Soil: slightly dry, depleted, sunny.  [+0, score 20]
07> add fertilizer
Soil: slightly dry, enriched, sunny.  [+0, score 20]
08> water plant
Soil: moist, enriched, sunny.  [+0, score 20]
09> wait one day
One day passes. Stage: branching juvenile. Upright green leaves.   [+0, score 20]
10> wait one day
One day passes. Stage: ripening. Upright green leaves.   [+20, score 40]
11> move to shade
Soil: dry, depleted, shaded.  [+0, score 40]
12> wait one day
One day passes. Stage: adult. Upright green leaves.   [+0, score 40]
13> inspect leaves
Upright green leaves.   [+0, score 40]
14> inspect roots
Thick developed roots.   [+0, score 40]
15> harvest mandrake
Thick developed roots. Upright green leaves. A sustained cry.  [+60, score 100]
```

### Variation 1

Grow and harvest an adult Mandrake with thick roots, upright green leaves and a sustained cry. Only waiting advances days. Light starts in shade. Soil is moist.

```text
01> read herbology book
Seedlings need two moist shaded days, no feed. Repot immediately at juvenile stage, then provide feed, sunlight and damp soil for two days. Repotting and sun dry soil. Finish in shade on dry soil. Avoid flooding and late watering.  [+0, score 0]
02> wait one day
One day passes. Stage: taller seedling. Upright green leaves.   [+0, score 0]
03> wait one day
One day passes. Stage: juvenile. Upright green leaves.   [+20, score 20]
04> repot plant
The larger pot drains some water.  [+0, score 20]
05> move to sunlight
Soil: slightly dry, depleted, sunny.  [+0, score 20]
06> add fertilizer
Soil: slightly dry, enriched, sunny.  [+0, score 20]
07> water plant
Soil: moist, enriched, sunny.  [+0, score 20]
08> wait one day
One day passes. Stage: branching juvenile. Upright green leaves.   [+0, score 20]
09> wait one day
One day passes. Stage: ripening. Upright green leaves.   [+20, score 40]
10> move to shade
Soil: dry, depleted, shaded.  [+0, score 40]
11> wait one day
One day passes. Stage: adult. Upright green leaves.   [+0, score 40]
12> inspect leaves
Upright green leaves.   [+0, score 40]
13> inspect roots
Thick developed roots.   [+0, score 40]
14> harvest mandrake
Thick developed roots. Upright green leaves. A sustained cry.  [+60, score 100]
```

## 03 · three-horcruxes

### Variation 0

Find exactly three Horcruxes among twelve artifacts. Select three distinct objects and destroy together in one irreversible ritual. Start with a clean wand and one fresh flower. Tests do not destroy artifacts.

```text
01> select box
Selected: box  [+0, score 0]
02> select watch
Selected: box, watch  [+0, score 0]
03> select locket
Selected: box, locket, watch  [+0, score 0]
04> destroy together
Three shadows dissolve. The chamber is clear.  [+100, score 100]
```

### Variation 1

Find exactly three Horcruxes among twelve artifacts. Select three distinct objects and destroy together in one irreversible ritual. Start with a clean wand and one fresh flower. Tests do not destroy artifacts.

```text
01> select goblet
Selected: goblet  [+0, score 0]
02> select crown
Selected: crown, goblet  [+0, score 0]
03> select watch
Selected: crown, goblet, watch  [+0, score 0]
04> destroy together
Three shadows dissolve. The chamber is clear.  [+100, score 100]
```

## 04 · rune-lock

### Variation 0

Extinguish all six seals and open the door. Only the two lit runes work each turn. Actions rotate the pair. Effects depend on seal states. A pulsing red seal rebounds two turns later. Open immediately when dark. Glowing seals: red, blue, green, yellow, white, purple. Lit runes: fire, wind.

```text
01> activate fire
Glowing seals: red, blue, purple. Lit runes: water, light.  [+45, score 45]
02> activate water
Glowing seals: blue, green, yellow. Lit runes: earth, shadow. Red pulses.  [+0, score 45]
03> activate earth
Glowing seals: yellow, white. Lit runes: fire, wind. Red sparks. Rebound next turn.  [+15, score 60]
04> activate fire
Glowing seals: red, green. Lit runes: water, light.  [+0, score 60]
05> activate water
Glowing seals: yellow, purple. Lit runes: earth, shadow.  [+0, score 60]
06> activate earth
Glowing seals: blue, green, yellow, white, purple. Lit runes: fire, wind.  [-45, score 15]
07> inspect door
Glowing seals: blue, green, yellow, white, purple. Lit runes: water, light.  [+0, score 15]
08> activate water
Glowing seals: red, blue, white, purple. Lit runes: earth, shadow.  [+15, score 30]
09> activate shadow
Glowing seals: red, green, yellow, purple. Lit runes: fire, wind.  [+0, score 30]
10> inspect door
Glowing seals: red, green, yellow, purple. Lit runes: water, light.  [+0, score 30]
11> activate water
Glowing seals: none. Lit runes: earth, shadow.  [+60, score 90]
12> open door
The barrier dissolves. You pass through the door.  [+10, score 100]
```

### Variation 1

Extinguish all six seals and open the door. Only the two lit runes work each turn. Actions rotate the pair. Effects depend on seal states. A pulsing red seal rebounds two turns later. Open immediately when dark. Glowing seals: red, blue, green, yellow, white, purple. Lit runes: fire, wind.

```text
01> activate fire
Glowing seals: red, yellow, purple. Lit runes: water, light.  [+45, score 45]
02> activate light
Glowing seals: green, yellow, white. Lit runes: earth, shadow.  [+0, score 45]
03> activate earth
Glowing seals: blue, white. Lit runes: fire, wind.  [+15, score 60]
04> inspect door
Glowing seals: blue, white. Lit runes: water, light.  [+0, score 60]
05> activate water
Glowing seals: red, white. Lit runes: earth, shadow.  [+0, score 60]
06> activate shadow
Glowing seals: red, green, yellow, purple. Lit runes: fire, wind.  [-30, score 30]
07> activate wind
Glowing seals: red, green, white, purple. Lit runes: water, light.  [+0, score 30]
08> activate light
Glowing seals: none. Lit runes: earth, shadow.  [+60, score 90]
09> open door
The barrier dissolves. You pass through the door.  [+10, score 100]
```

## 05 · poison-diagnosis

### Variation 0

Neutralize three magical poisons with at most three doses. Discharge only after 30 uninterrupted minutes conscious with normal vital signs. Only wait advances time. Visible signs: invisible, petrified, unconscious.

```text
01> read poison encyclopedia
a: glowing, unconscious | b: mute, unconscious | c: glowing, petrified | d: floating, mute | e: petrified, unconscious | f: glowing, mute | g: invisible, petrified | h: floating, invisible | i: floating, glowing | j: invisible, unconscious  [+0, score 0]
02> read antidote handbook
Among detected toxins treat earliest first in this priority list: e > a > f > c > b > i > d > j > g > h. Earlier toxins block later remedies. Charms only mask signs for ten minutes. Aura distinguishes letter pairs ab/cd/ef/gh/ij. Crystal identifies odd letters a,c,e,g,i.  [+0, score 0]
03> perform aura test
Aura bands: ab, cd, gh  [+0, score 0]
04> perform crystal test
Crystal traces (odd letters only): a, g  [+0, score 0]
05> administer antidote a
Doses used: 1. Visible signs: invisible, mute, petrified.  [+15, score 15]
06> administer antidote d
Doses used: 2. Visible signs: invisible, petrified.  [+20, score 35]
07> administer antidote g
Doses used: 3. Visible signs: alert, steady pulse, normal speech.  [+15, score 50]
08> wait 10 minutes
Ten minutes pass. Stable minutes: 10. Visible signs: alert, steady pulse, normal speech.  [+0, score 50]
09> wait 10 minutes
Ten minutes pass. Stable minutes: 20. Visible signs: alert, steady pulse, normal speech.  [+0, score 50]
10> wait 10 minutes
Ten minutes pass. Stable minutes: 30. Visible signs: alert, steady pulse, normal speech.  [+0, score 50]
11> check vital signs
Visible signs: alert, steady pulse, normal speech.  [+0, score 50]
12> discharge student
Alert and stable for 30 minutes.  [+50, score 100]
```

### Variation 1

Neutralize three magical poisons with at most three doses. Discharge only after 30 uninterrupted minutes conscious with normal vital signs. Only wait advances time. Visible signs: floating, invisible, unconscious.

```text
01> read poison encyclopedia
a: glowing, unconscious | b: mute, unconscious | c: glowing, petrified | d: floating, mute | e: petrified, unconscious | f: glowing, mute | g: invisible, petrified | h: floating, invisible | i: floating, glowing | j: invisible, unconscious  [+0, score 0]
02> read antidote handbook
Among detected toxins treat earliest first in this priority list: e > a > f > c > b > i > d > j > g > h. Earlier toxins block later remedies. Charms only mask signs for ten minutes. Aura distinguishes letter pairs ab/cd/ef/gh/ij. Crystal identifies odd letters a,c,e,g,i.  [+0, score 0]
03> perform aura test
Aura bands: ab, gh, ij  [+0, score 0]
04> perform crystal test
Crystal traces (odd letters only): none  [+0, score 0]
05> administer antidote b
Doses used: 1. Visible signs: floating, invisible, unconscious.  [+15, score 15]
06> administer antidote j
Doses used: 2. Visible signs: floating, invisible.  [+20, score 35]
07> administer antidote h
Doses used: 3. Visible signs: alert, steady pulse, normal speech.  [+15, score 50]
08> wait 10 minutes
Ten minutes pass. Stable minutes: 10. Visible signs: alert, steady pulse, normal speech.  [+0, score 50]
09> wait 10 minutes
Ten minutes pass. Stable minutes: 20. Visible signs: alert, steady pulse, normal speech.  [+0, score 50]
10> wait 10 minutes
Ten minutes pass. Stable minutes: 30. Visible signs: alert, steady pulse, normal speech.  [+0, score 50]
11> check vital signs
Visible signs: alert, steady pulse, normal speech.  [+0, score 50]
12> discharge student
Alert and stable for 30 minutes.  [+50, score 100]
```

## 06 · triwizard-maze

### Variation 0

Take the red, blue and green gems, then touch the Cup. Silver mist portals move you instantly. Some passages are one-way. Each gem opens its matching barriers. Avoid the snare. Broken lantern. Exits: east, south.

```text
01> move east
Cracked lantern. Exits: east, west.  [+0, score 0]
02> move east
Hedges close behind you. red gem. Exits: east.  [+0, score 0]
03> pick up red
Bag: red. Ivy statue. Exits: east.  [+20, score 20]
04> move east
Silver mist transports you. Stone fountain. Exits: north, south.  [+0, score 20]
05> move south
blue gem. Exits: north, east.  [+0, score 20]
06> pick up blue
Bag: blue, red. Ivy statue. Exits: north, east.  [+20, score 40]
07> move east
Stone fountain. Exits: east, west.  [+0, score 40]
08> move east
Hedges close behind you. Broken lantern. Exits: north, east.  [+0, score 40]
09> move east
Silver mist transports you. Broken lantern. Exits: north, south.  [+0, score 40]
10> move south
green gem. Exits: north, west.  [+0, score 40]
11> pick up green
Bag: blue, green, red. Stone fountain. Exits: north, west.  [+20, score 60]
12> move west
Ivy statue. Exits: east, south, west.  [+0, score 60]
13> move south
Triwizard Cup. Exits: north.  [+0, score 60]
14> touch cup
Three gems resonate. The Cup carries you to the arena.  [+40, score 100]
```

### Variation 1

Take the red, blue and green gems, then touch the Cup. Silver mist portals move you instantly. Some passages are one-way. Each gem opens its matching barriers. Avoid the snare. Ivy statue. Exits: south, west.

```text
01> move west
Cracked lantern. Exits: east, west.  [+0, score 0]
02> move west
Hedges close behind you. red gem. Exits: west.  [+0, score 0]
03> pick up red
Bag: red. Broken lantern. Exits: west.  [+20, score 20]
04> move west
Silver mist transports you. Cracked lantern. Exits: north, south.  [+0, score 20]
05> move south
blue gem. Exits: north, west.  [+0, score 20]
06> pick up blue
Bag: blue, red. Broken lantern. Exits: north, west.  [+20, score 40]
07> move west
Stone fountain. Exits: east, west.  [+0, score 40]
08> move west
Hedges close behind you. Ivy statue. Exits: north, west.  [+0, score 40]
09> move west
Silver mist transports you. Ivy statue. Exits: north, south.  [+0, score 40]
10> move south
green gem. Exits: north, east.  [+0, score 40]
11> pick up green
Bag: blue, green, red. Cracked lantern. Exits: north, east.  [+20, score 60]
12> move east
Ivy statue. Exits: east, south, west.  [+0, score 60]
13> move south
Triwizard Cup. Exits: north.  [+0, score 60]
14> touch cup
Three gems resonate. The Cup carries you to the arena.  [+40, score 100]
```

## 07 · time-turner

### Variation 0

Repair a Time-Turner. Send a watch exactly 60 minutes into the past, return it to the present, inspect it for damage or duplicates and submit the device. Repairs invalidate previous tests. Incorrect servicing may damage components.

```text
01> read manual
Replace a cracked core before glass work. Glass repair resets both rings. Dial wraps 0 to 210 by 30 minutes. Ring changes erase the anchor. Set anchor before crystal service. Restart after replacement.  [+0, score 0]
02> replace core
Core online. Calibration erased.  [+0, score 0]
03> repair hourglass
Sand flows. Rings reset to future, 150 minutes.  [+15, score 15]
04> rotate counterclockwise
120 minutes into the future. Anchor lost.  [+0, score 15]
05> rotate counterclockwise
90 minutes into the future. Anchor lost.  [+0, score 15]
06> rotate counterclockwise
60 minutes into the future. Anchor lost.  [+20, score 35]
07> reverse inner ring
60 minutes into the past. Anchor lost.  [+15, score 50]
08> set anchor
Return anchor bound to current rings.  [+0, score 50]
09> replace crystal
Clear crystal installed. Device switched off.  [+0, score 50]
10> activate device
Device on.  [+0, score 50]
11> test device
Watch departs. 60 minutes into the past.  [+0, score 50]
12> return watch
Back in the present. One intact original watch.  [+20, score 70]
13> inspect watch
One intact original watch.  [+0, score 70]
14> submit device
A single intact watch completes the one-hour round trip.  [+30, score 100]
```

### Variation 1

Repair a Time-Turner. Send a watch exactly 60 minutes into the past, return it to the present, inspect it for damage or duplicates and submit the device. Repairs invalidate previous tests. Incorrect servicing may damage components.

```text
01> read manual
Replace a cracked core before glass work. Glass repair resets both rings. Dial wraps 0 to 210 by 30 minutes. Ring changes erase the anchor. Set anchor before crystal service. Restart after replacement.  [+0, score 0]
02> replace core
Core online. Calibration erased.  [+0, score 0]
03> repair hourglass
Sand flows. Rings reset to future, 210 minutes.  [+15, score 15]
04> rotate clockwise
0 minutes into the future. Anchor lost.  [+0, score 15]
05> rotate clockwise
30 minutes into the future. Anchor lost.  [+0, score 15]
06> rotate clockwise
60 minutes into the future. Anchor lost.  [+20, score 35]
07> reverse inner ring
60 minutes into the past. Anchor lost.  [+15, score 50]
08> set anchor
Return anchor bound to current rings.  [+0, score 50]
09> replace crystal
Clear crystal installed. Device switched off.  [+0, score 50]
10> activate device
Device on.  [+0, score 50]
11> test device
Watch departs. 60 minutes into the past.  [+0, score 50]
12> return watch
Back in the present. One intact original watch.  [+20, score 70]
13> inspect watch
One intact original watch.  [+0, score 70]
14> submit device
A single intact watch completes the one-hour round trip.  [+30, score 100]
```

## 08 · creature-care

### Variation 0

Feed all five creatures once each morning and evening. Advance to evening, then night for the health check. Meals cannot be undone. Start in morning. Stock: meat 2, berries 2, woodlice 2, moonflower 1, apple 1, dragonfly 1, mushroom 1

```text
01> feed woodlice to bowtruckle
bowtruckle eats eagerly.  [+0, score 0]
02> feed meat to hippogriff
Hippogriff eats with a loud cry. Bowtruckle hides.  [+0, score 0]
03> feed mushroom to niffler
niffler eats eagerly.  [+0, score 0]
04> feed berries to mooncalf
mooncalf eats eagerly.  [+0, score 0]
05> feed woodlice to demiguise
demiguise eats eagerly.  [+0, score 0]
06> advance to evening
Moonflower blooms. Any unused mushroom spoils.  [+0, score 0]
07> feed dragonfly to bowtruckle
bowtruckle eats eagerly.  [+0, score 0]
08> feed meat to hippogriff
Hippogriff eats with a loud cry. Bowtruckle hides.  [+0, score 0]
09> feed apple to niffler
niffler eats eagerly.  [+0, score 0]
10> feed moonflower to mooncalf
mooncalf eats eagerly.  [+0, score 0]
11> feed berries to demiguise
demiguise eats eagerly.  [+0, score 0]
12> advance to night
hippogriff rests comfortably, well fed. niffler rests comfortably, well fed. bowtruckle rests comfortably, well fed. mooncalf rests comfortably, well fed. demiguise rests comfortably, well fed.  [+100, score 100]
```

### Variation 1

Feed all five creatures once each morning and evening. Advance to evening, then night for the health check. Meals cannot be undone. Start in morning. Stock: meat 2, berries 2, woodlice 2, moonflower 1, apple 1, dragonfly 1, mushroom 1

```text
01> feed dragonfly to bowtruckle
bowtruckle eats eagerly.  [+0, score 0]
02> feed meat to hippogriff
Hippogriff eats with a loud cry. Bowtruckle hides.  [+0, score 0]
03> feed mushroom to niffler
niffler eats eagerly.  [+0, score 0]
04> feed berries to mooncalf
mooncalf eats eagerly.  [+0, score 0]
05> feed woodlice to demiguise
demiguise eats eagerly.  [+0, score 0]
06> advance to evening
Moonflower blooms. Any unused mushroom spoils.  [+0, score 0]
07> feed woodlice to bowtruckle
bowtruckle eats eagerly.  [+0, score 0]
08> feed meat to hippogriff
Hippogriff eats with a loud cry. Bowtruckle hides.  [+0, score 0]
09> feed apple to niffler
niffler eats eagerly.  [+0, score 0]
10> feed moonflower to mooncalf
mooncalf eats eagerly.  [+0, score 0]
11> feed berries to demiguise
demiguise eats eagerly.  [+0, score 0]
12> advance to night
hippogriff rests comfortably, well fed. niffler rests comfortably, well fed. bowtruckle rests comfortably, well fed. mooncalf rests comfortably, well fed. demiguise rests comfortably, well fed.  [+100, score 100]
```

## 09 · ritual-circle

### Variation 0

Restore eight artifacts at positions 1 (north) through 8 clockwise. One tablet is corrupt: ALL its statements are false. Every other statement is true. Adjacent includes 8 and 1. Activate once to test the barrier.

```text
01> read tablet a
sun is north. moon is opposite sun. star is not beside eye.  [+0, score 0]
02> read tablet b
star is beside flame. key is opposite eye. moon is even.  [+0, score 0]
03> read tablet c
feather immediately follows star clockwise. eye is opposite feather. If flame is even then eye is odd.  [+0, score 0]
04> read tablet d
key is beside moon. flame is two steps clockwise from key. Exactly one of sun and flame is beside leaf.  [+0, score 0]
05> read tablet e
leaf is beside sun. Two objects separate star and moon on the shorter arc. feather is not beside leaf.  [+0, score 0]
06> place sun at 1
Clockwise from north: sun, _, _, _, _, _, _, _  [+0, score 0]
07> place star at 2
Clockwise from north: sun, star, _, _, _, _, _, _  [+0, score 0]
08> place feather at 3
Clockwise from north: sun, star, feather, _, _, _, _, _  [+0, score 0]
09> place key at 4
Clockwise from north: sun, star, feather, key, _, _, _, _  [+0, score 0]
10> place moon at 5
Clockwise from north: sun, star, feather, key, moon, _, _, _  [+0, score 0]
11> place flame at 6
Clockwise from north: sun, star, feather, key, moon, flame, _, _  [+0, score 0]
12> place eye at 7
Clockwise from north: sun, star, feather, key, moon, flame, eye, _  [+0, score 0]
13> place leaf at 8
Clockwise from north: sun, star, feather, key, moon, flame, eye, leaf  [+0, score 0]
14> activate circle
A continuous golden barrier surrounds the chamber.  [+100, score 100]
```

### Variation 1

Restore eight artifacts at positions 1 (north) through 8 clockwise. One tablet is corrupt: ALL its statements are false. Every other statement is true. Adjacent includes 8 and 1. Activate once to test the barrier.

```text
01> read tablet a
key is north. feather is opposite key. eye is not beside moon.  [+0, score 0]
02> read tablet b
sun immediately follows eye clockwise. moon is opposite sun. If star is even then moon is odd.  [+0, score 0]
03> read tablet c
leaf is beside feather. star is two steps clockwise from leaf. Exactly one of key and star is beside flame.  [+0, score 0]
04> read tablet d
eye is beside star. leaf is opposite moon. feather is even.  [+0, score 0]
05> read tablet e
flame is beside key. Two objects separate eye and feather on the shorter arc. sun is not beside flame.  [+0, score 0]
06> place key at 1
Clockwise from north: key, _, _, _, _, _, _, _  [+0, score 0]
07> place eye at 2
Clockwise from north: key, eye, _, _, _, _, _, _  [+0, score 0]
08> place sun at 3
Clockwise from north: key, eye, sun, _, _, _, _, _  [+0, score 0]
09> place leaf at 4
Clockwise from north: key, eye, sun, leaf, _, _, _, _  [+0, score 0]
10> place feather at 5
Clockwise from north: key, eye, sun, leaf, feather, _, _, _  [+0, score 0]
11> place star at 6
Clockwise from north: key, eye, sun, leaf, feather, star, _, _  [+0, score 0]
12> place moon at 7
Clockwise from north: key, eye, sun, leaf, feather, star, moon, _  [+0, score 0]
13> place flame at 8
Clockwise from north: key, eye, sun, leaf, feather, star, moon, flame  [+0, score 0]
14> activate circle
A continuous golden barrier surrounds the chamber.  [+100, score 100]
```

## 10 · restricted-section

### Variation 0

From entrance retrieve the manuscript and return undetected. Route: entrance - hallway - (west or east) - reading - gate (unlock here) - archive. Each action advances patrols before detection at your destination. Filch sees, cat hears and smells, ghost senses magic. Gear works immediately and for cloak 4, silence 3, scent mask 3 more turns. Freeze stops two patrol ticks including this one. One stone diverts one guard for this and next turn. Each item single-use. At entrance. Nearby: filch in hallway.

```text
01> move to hallway
At hallway. Nearby: filch in west, ghost in east.  [+0, score 0]
02> move to east
At east. Nearby: filch in reading, cat in reading, ghost in reading.  [+0, score 0]
03> move to reading
At reading. Nearby: filch in west, cat in east, ghost in gate.  [+15, score 15]
04> move to gate
At gate. Nearby: cat in reading, ghost in archive.  [+15, score 30]
05> freeze time
freeze time active. At gate. Nearby: cat in reading, ghost in archive.  [+0, score 30]
06> unlock gate
Gate unlocked. At gate. Nearby: cat in reading, ghost in archive.  [+0, score 30]
07> move to archive
At archive. Nearby: cat in gate, ghost in gate.  [+15, score 45]
08> take manuscript
Book secured. West seals shut. Filch turns back. The book chimes every other turn. The manuscript chimes. At archive. Nearby: quiet.  [+20, score 65]
09> cast silence
cast silence active. At archive. Nearby: quiet.  [+0, score 65]
10> move to gate
At gate. Nearby: filch in reading, cat in reading, ghost in reading.  [+0, score 65]
11> move to reading
At reading. Nearby: filch in west, cat in gate, ghost in gate.  [+0, score 65]
12> move to east
At east. Nearby: filch in hallway, cat in reading.  [+0, score 65]
13> move to hallway
At hallway. Nearby: filch in west, cat in east.  [+0, score 65]
14> move to entrance
Outside with the manuscript. No alarm sounds.  [+35, score 100]
```

### Variation 1

From entrance retrieve the manuscript and return undetected. Route: entrance - hallway - (west or east) - reading - gate (unlock here) - archive. Each action advances patrols before detection at your destination. Filch sees, cat hears and smells, ghost senses magic. Gear works immediately and for cloak 4, silence 3, scent mask 3 more turns. Freeze stops two patrol ticks including this one. One stone diverts one guard for this and next turn. Each item single-use. At entrance. Nearby: filch in hallway.

```text
01> distract cat
The stone draws cat away. At entrance. Nearby: quiet.  [+0, score 0]
02> move to hallway
At hallway. Nearby: cat in east.  [+0, score 0]
03> move to east
At east. Nearby: cat in reading.  [+0, score 0]
04> move to reading
At reading. Nearby: cat in gate, ghost in gate.  [+15, score 15]
05> move to gate
At gate. Nearby: cat in reading, ghost in reading.  [+15, score 30]
06> unlock gate
Gate unlocked. At gate. Nearby: filch in reading.  [+0, score 30]
07> move to archive
At archive. Nearby: quiet.  [+15, score 45]
08> freeze time
freeze time active. At archive. Nearby: quiet.  [+0, score 45]
09> take manuscript
Book secured. West seals shut. Filch turns back. The book chimes every other turn. The manuscript chimes. At archive. Nearby: quiet.  [+20, score 65]
10> cast silence
cast silence active. At archive. Nearby: cat in gate, ghost in gate.  [+0, score 65]
11> move to gate
At gate. Nearby: cat in reading, ghost in archive.  [+0, score 65]
12> move to reading
At reading. Nearby: cat in east, ghost in gate.  [+0, score 65]
13> move to east
At east. Nearby: cat in reading, ghost in reading.  [+0, score 65]
14> move to hallway
At hallway. Nearby: ghost in east.  [+0, score 65]
15> move to entrance
Outside with the manuscript. No alarm sounds.  [+35, score 100]
```
