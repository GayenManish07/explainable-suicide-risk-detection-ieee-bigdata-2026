"""
Deterministic validation and compilation script for the 378 zero-shot Claude test annotations.
Compiles the offline zero-shot risk/evidence/factor annotations and compares against the grounded Claude baseline.
"""
import os; import pandas as pd; BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# =====================================================================
# ZERO-SHOT ANNOTATION - No training data grounding
# Pure inference based on reading each post and my own understanding
# of suicide risk assessment
# =====================================================================
# Risk levels:
#   Indicator - emotional distress but no explicit suicidal content
#   Ideation  - wishes/thoughts of dying
#   Behavior  - active planning, preparation, method-seeking
#   Attempt   - actual attempt described (past or ongoing)
#
# Evidence: key phrases from post supporting the risk level
# Factors: psychiatric risk factors evident in the post

data = [
    # === BATCH 1 ===
    # P00008-P00012: Same user, long posts. Expresses "want to kill myself", "killing myself is best option" — clear ideation with extensive context
    ("P00008", "Ideation", "I want to kill myself because of her; I feel like killing myself is best option; feel like killing myself",
     "['hopelessness', 'low self-esteem', 'dysfunctional family', 'mental health issues', 'poor social support', 'emotion dysregulation', 'interpersonal difficulty', 'stressful life event', 'psychological capital', 'interpersonal violence', 'traumatic experience']"),
    ("P00009", "Ideation", "I want to kill myself because of her; I feel like killing myself is best option; feel like killing myself",
     "['hopelessness', 'low self-esteem', 'dysfunctional family', 'mental health issues', 'poor social support', 'emotion dysregulation', 'interpersonal difficulty', 'stressful life event', 'psychological capital', 'interpersonal violence', 'traumatic experience']"),
    ("P00010", "Ideation", "I want to kill myself because of her; I feel like killing myself is best option; feel like killing myself",
     "['hopelessness', 'low self-esteem', 'dysfunctional family', 'mental health issues', 'poor social support', 'emotion dysregulation', 'interpersonal difficulty', 'stressful life event', 'psychological capital', 'interpersonal violence', 'traumatic experience']"),
    ("P00011", "Ideation", "I want to kill myself because of her; I feel like killing myself is best option; feel like killing myself",
     "['hopelessness', 'low self-esteem', 'dysfunctional family', 'mental health issues', 'poor social support', 'emotion dysregulation', 'interpersonal difficulty', 'stressful life event', 'psychological capital', 'interpersonal violence', 'traumatic experience']"),
    ("P00012", "Ideation", "I want to kill myself because of her; I feel like killing myself is best option; feel like killing myself",
     "['hopelessness', 'low self-esteem', 'dysfunctional family', 'mental health issues', 'poor social support', 'emotion dysregulation', 'interpersonal difficulty', 'stressful life event', 'psychological capital', 'interpersonal violence', 'traumatic experience']"),
    # P00013: "My family does make me feel suicidal too" — expresses suicidal feelings
    ("P00013", "Ideation", "My family does make me feel suicidal",
     "['dysfunctional family', 'poor social support', 'interpersonal difficulty', 'low self-esteem', 'emotion dysregulation', 'traumatic experience']"),
    # P00014: Distressed about family, anxiety, depression, BUT no suicidal statement
    ("P00014", "Indicator", "none",
     "['mental health issues', 'dysfunctional family', 'low self-esteem', 'poor social support', 'interpersonal difficulty', 'emotion dysregulation', 'hopelessness', 'interpersonal violence', 'stressful life event']"),

    # P00156: "im killing myself anyways" "do not wish to live any longer"
    ("P00156", "Ideation", "im killing myself anyways; do not wish to live any longer",
     "['hopelessness', 'traumatic experience', 'interpersonal difficulty']"),
    # P00157: Has specific method (roof/jumping), is "trying to garner courage" — active planning
    ("P00157", "Behavior", "means of suicide at my disposal; on the roof where i can jump to my death; trying to garner the courage to do so",
     "['hopelessness', 'suicide means (with access)', 'emotion dysregulation', 'sense of responsibility', 'meaning in life']"),
    # P00158: "tired i do not want to try anymore" — distress, no explicit suicidal content
    ("P00158", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),
    # P00159: "want to stop living tonight" — active desire
    ("P00159", "Ideation", "i want to stop living tonight; every single person would be better off without me",
     "['hopelessness', 'low self-esteem', 'poor social support']"),
    # P00160: "finally kill myself...going to do it tonight" — imminent plan
    ("P00160", "Behavior", "finally kill myself; going to do it tonight",
     "['hopelessness', 'suicide means (with access)']"),
    # P00161: "in 19 hours i will be dead" — definite plan with timeline
    ("P00161", "Behavior", "in 19 hours i will be dead; i have made my decision; not going to change my mind",
     "['hopelessness', 'sense of responsibility', 'prior self-harm or suicidal thought/attempt']"),
    # P00162: "going to try tonight" — imminent plan
    ("P00162", "Behavior", "i am going to try tonight",
     "['hopelessness', 'emotion dysregulation', 'interpersonal difficulty', 'low self-esteem']"),
    # P00163: "trying tonight...going to get drunk and gather the courage to jump" — specific method + plan
    ("P00163", "Behavior", "trying tonight; going to get drunk and gather the courage to jump",
     "['hopelessness', 'suicide means (with access)', 'substance use']"),
    # P00164: "this attempt" "i am harming myself" — references attempt + active self-harm
    ("P00164", "Attempt", "this attempt; i am harming myself",
     "['prior self-harm or suicidal thought/attempt', 'interpersonal violence', 'hopelessness']"),

    # P00222: "what is the point" — distress, no explicit suicidal content
    ("P00222", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),
    # P00223: Finding community, "when thoughts get persistent" — indicators of suicidal thoughts but seeking support
    ("P00223", "Indicator", "none",
     "['coping strategy', 'social support', 'prior self-harm or suicidal thought/attempt']"),
    # P00224: "squeeze me so tight i die" — possibly metaphorical but suicidal undertone
    ("P00224", "Ideation", "squeeze me so tight i die",
     "['poor social support', 'emotion dysregulation']"),
    # P00225: "it doesn't end until you end it" — clear suicidal ideation
    ("P00225", "Ideation", "it doesn't end until you end it",
     "['hopelessness']"),
    # P00226: "what if i want to be dead" — expresses desire
    ("P00226", "Ideation", "what if i want to be dead",
     "['hopelessness', 'meaning in life']"),
    # P00227: "wasnt meant to be here" — existential despair, passive ideation
    ("P00227", "Ideation", "wasnt meant to be here; this is all a mistake",
     "['hopelessness', 'emotion dysregulation', 'meaning in life']"),
    # P00228: General statement about suffering — no explicit suicidal content
    ("P00228", "Indicator", "none",
     "['hopelessness']"),
    # P00229: Loneliness description — distress indicator
    ("P00229", "Indicator", "none",
     "['poor social support', 'emotion dysregulation']"),
    # P00230: "constantly crave for it" "im not real" — craving death/dissociation
    ("P00230", "Ideation", "constantly crave for it; im not real",
     "['emotion dysregulation', 'hopelessness', 'prior self-harm or suicidal thought/attempt']"),
    # P00231: "feel so lonely" — distress
    ("P00231", "Indicator", "none",
     "['poor social support', 'emotion dysregulation']"),
    # P00232: "suffocate my own universe in the near future" — metaphorical suicide ideation
    ("P00232", "Ideation", "im gonna suffocate my own universe in the near future; fuck this gift of life",
     "['hopelessness', 'low self-esteem', 'emotion dysregulation', 'meaning in life', 'psychological capital']"),
    # P00233: "brain is screaming begging me to kill myself" — clear ideation
    ("P00233", "Ideation", "brain is screaming begging me to kill myself; dont wanna be here anymore",
     "['hopelessness', 'emotion dysregulation', 'prior self-harm or suicidal thought/attempt']"),

    # P00273: "pray for arrival in heaven to give my family the insurance money" — passive ideation
    ("P00273", "Ideation", "pray for arrival in heaven to give my family the insurance money",
     "['hopelessness', 'mental health issues', 'stressful life event', 'physical health/characteristic', 'low socio-economic status', 'sense of responsibility']"),
    # P00274: "take me home to heaven tonight" — desire to die
    ("P00274", "Ideation", "take me home to heaven tonight",
     "['hopelessness']"),
    # P00275: "deliver me and my family from this world ASAP" — desire to die
    ("P00275", "Ideation", "deliver me and my family from this world ASAP",
     "['hopelessness', 'stressful life event']"),
    # P00276: "can I make it the next 60 years" — fear, not explicit suicidal content
    ("P00276", "Indicator", "none",
     "['hopelessness', 'psychological capital']"),
    # P00277: "afraid of the future" — anxiety, not suicidal
    ("P00277", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),
    # P00278: Frustration about money — no suicidal content
    ("P00278", "Indicator", "none",
     "['low socio-economic status', 'stressful life event']"),
    # P00279: Positive statement — "today was a good day" "I am good"
    ("P00279", "Indicator", "none",
     "['coping strategy', 'psychological capital']"),
    # P00280: "Maybe the world will end today? That would make things easier" — passive wish
    ("P00280", "Ideation", "Maybe the world will end today; That would make things easier",
     "['hopelessness']"),
    # P00281: "Can the world stop spinning?" — distress, metaphorical
    ("P00281", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),
    # P00282: Same as above
    ("P00282", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),
    # P00283: "why can't it be my last one... just wake up in heaven tomorrow" — passive death wish
    ("P00283", "Ideation", "why can't it be my last one; just wake up in heaven tomorrow",
     "['hopelessness']"),
    # P00284: "ready for it to be the last! I want life on planet earth to end now" — death wish
    ("P00284", "Ideation", "ready for it to be the last; I want life on planet earth to end now",
     "['hopelessness', 'stressful life event']"),

    # P00351: Confused about feelings, no suicidal content — "sorry for wasting your time"
    ("P00351", "Indicator", "none",
     "['emotion dysregulation', 'low self-esteem']"),
    # P00352: Asking about what happens after failed attempt — implies planning/thinking about it
    ("P00352", "Ideation", "fail a suicide attempt",
     "['prior self-harm or suicidal thought/attempt']"),
    # P00353: "gonna try asphyxiation" — specific method planned
    ("P00353", "Behavior", "gonna try asphyxiation; I don't have any other methods",
     "['hopelessness', 'suicide means (with access)', 'sense of responsibility']"),
    # P00354: Irritable, in pain, "can't endure" — distress indicator
    ("P00354", "Indicator", "none",
     "['emotion dysregulation', 'low self-esteem', 'hopelessness', 'interpersonal difficulty']"),
    # P00355: Poetic about death as "salvation" — ideation through metaphor
    ("P00355", "Ideation", "I prefer salvation; for others a savior I come",
     "['hopelessness', 'meaning in life']"),
    # P00356: "don't want to have to continue" — passive ideation
    ("P00356", "Ideation", "I don't want to have to continue",
     "['emotion dysregulation', 'hopelessness', 'low self-esteem']"),
    # P00357: "Please someone just kill me" — ideation
    ("P00357", "Ideation", "Please someone just kill me",
     "['emotion dysregulation', 'mental health issues', 'prior self-harm or suicidal thought/attempt']"),
    # P00358: "this is the only way out" "sick of being here" — ideation
    ("P00358", "Ideation", "this is the only way out; so sick of being here; gladly trade my life",
     "['hopelessness', 'low self-esteem', 'poor school performance', 'emotion dysregulation', 'sense of responsibility']"),
    # P00359: Dream about being stabbed — distress, no explicit suicidal content
    ("P00359", "Indicator", "none",
     "['emotion dysregulation', 'interpersonal difficulty']"),
    # P00360: References "suicidal nonsense" — acknowledges suicidal thoughts
    ("P00360", "Ideation", "suicidal",
     "['emotion dysregulation', 'prior self-harm or suicidal thought/attempt']"),

    # === BATCH 2 ===
    # P00361: Hurting self to force basic activities — self-harm behavior
    ("P00361", "Behavior", "manipulate myself into drinking it by hurting myself; injure my arm",
     "['prior self-harm or suicidal thought/attempt', 'emotion dysregulation', 'cognitive deficits']"),
    # P00362: "want to go" but "it'll hurt people" — ideation with hesitation
    ("P00362", "Ideation", "really just want to go; only going to get worse",
     "['emotion dysregulation', 'hopelessness', 'prior self-harm or suicidal thought/attempt', 'cognitive deficits']"),
    # P00525: "thinking about suicide methods" "jump in front of that car" — active ideation with methods
    ("P00525", "Behavior", "jump in front of that car; jump from it; day is full of thinking about suicide methods",
     "['hopelessness', 'emotion dysregulation', 'mental health issues', 'prior self-harm or suicidal thought/attempt', 'interpersonal difficulty']"),
    # P00526: Dreams of committing suicide — ideation
    ("P00526", "Ideation", "dream about committing suicide; tried to commit suicide multiple times when sleeping",
     "['prior self-harm or suicidal thought/attempt', 'mental health issues']"),
    # P00527: "urges to jump out of my decently big window" — impulsive ideation
    ("P00527", "Ideation", "sudden urges to jump out of my decently big window",
     "['emotion dysregulation', 'mental health issues']"),
    # P00528: Angry at father — distress
    ("P00528", "Indicator", "none",
     "['dysfunctional family', 'interpersonal violence', 'emotion dysregulation']"),
    # P00529: "procrastinate...feeling useless" — distress
    ("P00529", "Indicator", "none",
     "['low self-esteem', 'hopelessness']"),
    # P00530: Stress about school deadlines — distress
    ("P00530", "Indicator", "none",
     "['emotion dysregulation', 'stressful life event', 'poor school performance']"),
    # P00531: Wanting to cry in pool — emotional, not suicidal
    ("P00531", "Indicator", "none",
     "['emotion dysregulation']"),
    # P00532: "feel suicidal tonight" "nothing left for me to live for"
    ("P00532", "Ideation", "I feel suicidal tonight; nothing left for me to live for",
     "['hopelessness', 'poor social support']"),
    # P00533: About ex calling — stress
    ("P00533", "Indicator", "none",
     "['interpersonal difficulty', 'stressful life event']"),
    # P00534: "making me really ill now and more suicidal" — ideation
    ("P00534", "Ideation", "making me more suicidal",
     "['interpersonal difficulty', 'stressful life event', 'mental health issues', 'emotion dysregulation']"),
    # P00535: "going to die anyway so what's the point" — ideation
    ("P00535", "Ideation", "I'm going to die anyway so what's the point",
     "['hopelessness', 'low self-esteem']"),
    # P00536: "cant go on anymore" — farewell post
    ("P00536", "Ideation", "I cant go on anymore",
     "['hopelessness', 'poor social support', 'emotion dysregulation']"),
    # P00537: "lost the will to live anymore" — ideation
    ("P00537", "Ideation", "lost the will to live anymore",
     "['hopelessness', 'interpersonal difficulty', 'poor social support']"),
    # P00538: "IS THERE ANY EASY WAY TO KILL YOURSELF" — method-seeking
    ("P00538", "Behavior", "EASY WAY TO KILL YOURSELF",
     "['suicide means (with access)', 'hopelessness']"),
    # P00539: "had enough of my life" — ideation
    ("P00539", "Indicator", "none",
     "['hopelessness', 'stressful life event', 'interpersonal difficulty']"),
    # P00540: Angry, "FUCK LIFE" — distress
    ("P00540", "Indicator", "none",
     "['hopelessness', 'interpersonal difficulty', 'emotion dysregulation', 'low self-esteem']"),
    # P00541: "waiting for death" — passive ideation
    ("P00541", "Ideation", "waiting for death; all I've ever known was pain",
     "['hopelessness', 'emotion dysregulation']"),
    # P00542: "another statistic why not sooner than later" — ideation
    ("P00542", "Ideation", "another statistic why not sooner than later",
     "['hopelessness']"),
    # P00543: "it's gonna happen the sooner the better" — planning intent
    ("P00543", "Behavior", "it's gonna happen the sooner the better",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt']"),
    # P00544: Planning with playlist timer, mentions self-harm and notes
    ("P00544", "Behavior", "whenever my playlist of music ends I'm committing the big S; I'll probably self harm; written out a few notes",
     "['hopelessness', 'poor social support', 'low self-esteem', 'prior self-harm or suicidal thought/attempt', 'suicide means (with access)', 'coping strategy']"),
    # P00545: "Ready to end it" "nothing to live for" — ideation
    ("P00545", "Ideation", "Ready to end it; nothing to live for",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt']"),
    # P00546: "grabbed a random bottle of pill...consumed as much as I could" — active attempt
    ("P00546", "Attempt", "grabbed a random bottle of pill; consumed as much as I could",
     "['emotion dysregulation', 'suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    # P00547: Multiple past attempts, tied noose in preparation
    ("P00547", "Attempt", "tried to hang myself; downed the bottle; tied a noose when I woke up in preparation",
     "['dysfunctional family', 'interpersonal violence', 'traumatic experience', 'prior self-harm or suicidal thought/attempt', 'suicide means (with access)', 'hopelessness', 'mental health issues']"),
    # P00548: "tying the noose now" — imminent attempt
    ("P00548", "Attempt", "tying the noose now",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt', 'suicide means (with access)', 'emotion dysregulation', 'coping strategy']"),

    # P00704: "would like to die" "most brutal death possible" — ideation
    ("P00704", "Ideation", "I would like to die; putting myself through the most brutal death possible would be the best way to go",
     "['mental health issues', 'hopelessness', 'physical health/characteristic', 'poor social support', 'traumatic experience', 'emotion dysregulation']"),
    # P00705: Deep distress, crisis, but no explicit "I want to die"
    ("P00705", "Indicator", "none",
     "['mental health issues', 'poor social support', 'interpersonal difficulty', 'emotion dysregulation', 'hopelessness', 'traumatic experience']"),
    # P00706: "planning my estate" "begin planning to get rid of my things" — preparation
    ("P00706", "Behavior", "planning my estate; begin planning to get rid of my things",
     "['hopelessness', 'poor social support', 'interpersonal difficulty', 'dysfunctional family', 'emotion dysregulation', 'traumatic experience']"),
    # P00707: "It's over for me...I am done" — ideation
    ("P00707", "Ideation", "It's over for me; I am done",
     "['hopelessness', 'poor social support', 'interpersonal difficulty', 'emotion dysregulation']"),
    # P00708: "I'm dead already" "making progress preparing my estate" — preparation behavior
    ("P00708", "Behavior", "I'm dead already; making progress preparing my estate",
     "['hopelessness', 'poor social support', 'interpersonal difficulty', 'emotion dysregulation', 'prior self-harm or suicidal thought/attempt', 'mental health issues']"),
    # P00709: "slept with my pistol" "finish my will" — access to means + estate planning
    ("P00709", "Behavior", "slept with my pistol; finish my will; I am done",
     "['hopelessness', 'poor social support', 'interpersonal difficulty', 'suicide means (with access)', 'traumatic experience', 'emotion dysregulation']"),
    # P00710: "have to do it soon" hitting self — escalating
    ("P00710", "Behavior", "I have to do it soon; hitting myself in the legs with the rubber mallet",
     "['hopelessness', 'emotion dysregulation', 'prior self-harm or suicidal thought/attempt', 'poor social support']"),

    # P00810: "buy a glock and shoot myself in the forest" — specific method planned
    ("P00810", "Behavior", "buy a glock and shoot myself in the forest",
     "['hopelessness', 'suicide means (with access)', 'poor social support']"),
    # P00811: "want to shoot my fucking brains out" — ideation
    ("P00811", "Ideation", "want to shoot my fucking brains out; rather be dead",
     "['interpersonal difficulty', 'emotion dysregulation', 'hopelessness', 'coping strategy']"),
    # P00812: "hate myself" "not real" — distress, dissociation
    ("P00812", "Indicator", "none",
     "['low self-esteem', 'emotion dysregulation']"),
    # P00813: "want to buy a gun and kill myself" — method + ideation, but "not gonna do it yet"
    ("P00813", "Ideation", "want to buy a gun and kill myself in the forest; not gonna do it yet",
     "['interpersonal difficulty', 'emotion dysregulation', 'hopelessness', 'suicide means (with access)']"),
    # P00814: "finally shoot myself" — intent
    ("P00814", "Ideation", "never talking to anyone ever again until i have the courage to finally shoot myself",
     "['hopelessness', 'poor social support', 'suicide means (with access)']"),
    # P00815: "best option for me" "embrace the sweet nothing of the void" — ideation
    ("P00815", "Ideation", "best option for me; embrace the sweet nothing of the void",
     "['hopelessness', 'meaning in life', 'low self-esteem']"),
    # P00816: "get one soon" — vague, likely means gun
    ("P00816", "Behavior", "get one soon",
     "['suicide means (with access)']"),

    # P00940-P00942: "plan on killing myself soon" — plan stated
    ("P00940", "Behavior", "I plan on killing myself soon",
     "['mental health issues', 'poor social support', 'hopelessness', 'emotion dysregulation', 'interpersonal difficulty']"),
    ("P00941", "Behavior", "I plan on killing myself soon",
     "['mental health issues', 'poor social support', 'hopelessness', 'emotion dysregulation', 'interpersonal difficulty']"),
    ("P00942", "Behavior", "I plan on killing myself soon",
     "['mental health issues', 'poor social support', 'hopelessness', 'emotion dysregulation', 'interpersonal difficulty']"),
    # P00943-P00947: Plan + specific methods (shotgun, train tracks)
    ("P00943", "Behavior", "plan on killing myself soon; buy a shotgun; train tracks within walking distance",
     "['mental health issues', 'poor social support', 'hopelessness', 'suicide means (with access)', 'emotion dysregulation']"),
    ("P00944", "Behavior", "plan on killing myself soon; buy a shotgun; train tracks within walking distance",
     "['mental health issues', 'poor social support', 'hopelessness', 'suicide means (with access)', 'emotion dysregulation']"),
    ("P00945", "Behavior", "plan on killing myself soon; buy a shotgun; train tracks within walking distance",
     "['mental health issues', 'poor social support', 'hopelessness', 'suicide means (with access)', 'emotion dysregulation']"),
    ("P00946", "Behavior", "plan on killing myself soon; buy a shotgun; train tracks within walking distance",
     "['mental health issues', 'poor social support', 'hopelessness', 'suicide means (with access)', 'emotion dysregulation']"),
    ("P00947", "Behavior", "plan on killing myself soon; buy a shotgun; train tracks within walking distance",
     "['mental health issues', 'poor social support', 'hopelessness', 'suicide means (with access)', 'emotion dysregulation']"),

    # P01053: "do it before she comes back" "have a blade beside me" — imminent
    ("P01053", "Behavior", "I should do it before she comes back; I have a blade beside me",
     "['hopelessness', 'low self-esteem', 'sense of responsibility', 'suicide means (with access)', 'dysfunctional family']"),
    # P01054: "want to die" but "won't" — ideation with restraint
    ("P01054", "Ideation", "i want to die i really want to die but i won't",
     "['hopelessness', 'low self-esteem', 'emotion dysregulation', 'poor social support']"),

    # === BATCH 3 ===
    ("P01055", "Ideation", "i want to stab and beat the shit out of myself; i should die a long painful death; people wouldn't hesitate to put a bullet in my head",
     "['low self-esteem', 'hopelessness', 'emotion dysregulation', 'poor social support']"),
    ("P01056", "Ideation", "a button i could just press and drop dead",
     "['hopelessness']"),
    ("P01057", "Attempt", "found some random pills put them in my mouth and spat them out",
     "['hopelessness', 'suicide means (with access)', 'prior self-harm or suicidal thought/attempt', 'low self-esteem']"),
    ("P01058", "Attempt", "i took these pills idk what they are only about 7",
     "['prior self-harm or suicidal thought/attempt', 'suicide means (with access)']"),
    ("P01059", "Attempt", "if i'm dying or something; i kind of don't want to die right now",
     "['prior self-harm or suicidal thought/attempt']"),
    ("P01060", "Attempt", "Am i dying",
     "['prior self-harm or suicidal thought/attempt']"),
    ("P01061", "Behavior", "Can you overdose on valerian root",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01062", "Attempt", "5 valerian root pills and 3 others",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01063", "Attempt", "I took them like 2-3 hours ago; now i feel a bit nauseous",
     "['prior self-harm or suicidal thought/attempt', 'suicide means (with access)']"),
    ("P01064", "Attempt", "I should have taken more",
     "['prior self-harm or suicidal thought/attempt', 'hopelessness']"),
    ("P01065", "Ideation", "i should have died",
     "['hopelessness', 'low self-esteem', 'mental health issues', 'prior self-harm or suicidal thought/attempt']"),
    ("P01066", "Behavior", "I'm in a bath i have a blade; i really should",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),

    # P01117-P01134: Overdose cluster user
    ("P01117", "Attempt", "I'm overdosing",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01118", "Behavior", "I'm about to do suicide by cop",
     "['suicide means (with access)']"),
    ("P01119", "Attempt", "I've been overdosing",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt', 'stressful life event']"),
    ("P01120", "Behavior", "I'm about to overdose",
     "['suicide means (with access)', 'poor social support']"),
    ("P01121", "Behavior", "Im about to overdose",
     "['suicide means (with access)', 'poor social support']"),
    ("P01122", "Attempt", "I just overdosed",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01123", "Ideation", "Obviously I'm being driven to suicide",
     "['stressful life event', 'hopelessness']"),
    ("P01124", "Attempt", "I'm just overdosing until I'm dead",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt', 'hopelessness']"),
    ("P01125", "Behavior", "Im planning to overdose",
     "['suicide means (with access)', 'poor social support']"),
    ("P01126", "Behavior", "I'm about to overdose",
     "['suicide means (with access)', 'hopelessness']"),
    ("P01127", "Behavior", "I'm planning to overdose",
     "['suicide means (with access)']"),
    ("P01128", "Indicator", "none",
     "['emotion dysregulation', 'interpersonal difficulty']"),
    ("P01129", "Behavior", "I'm about to drug myself to death",
     "['suicide means (with access)']"),
    ("P01130", "Attempt", "I just overdosed",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01131", "Attempt", "I just overdosed again",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt', 'hopelessness']"),
    ("P01132", "Ideation", "I feel like doing something that could get me killed",
     "['hopelessness']"),
    ("P01133", "Indicator", "none",
     "['emotion dysregulation']"),
    ("P01134", "Behavior", "I'm about to overdose",
     "['suicide means (with access)']"),

    # P01174-P01181
    ("P01174", "Indicator", "none",
     "['low self-esteem', 'poor social support', 'hopelessness']"),
    ("P01175", "Ideation", "Im suicidal and need help",
     "['prior self-harm or suicidal thought/attempt', 'coping strategy']"),
    ("P01176", "Ideation", "My life is going to end in lonelyness and suicide",
     "['hopelessness', 'low self-esteem', 'poor social support']"),
    ("P01177", "Ideation", "I should be dead; Killmee",
     "['low self-esteem', 'hopelessness', 'prior self-harm or suicidal thought/attempt']"),
    ("P01178", "Ideation", "I should die",
     "['low self-esteem', 'hopelessness', 'interpersonal difficulty']"),
    ("P01179", "Behavior", "Im gonna attempt to kill myself on august 18th",
     "['hopelessness', 'low self-esteem', 'interpersonal difficulty', 'poor social support']"),
    ("P01180", "Behavior", "Ill probably kill myself in august",
     "['hopelessness', 'low self-esteem', 'prior self-harm or suicidal thought/attempt', 'poor social support']"),
    ("P01181", "Ideation", "You might as well live",
     "['hopelessness', 'suicide means (with access)']"),

    # P01282-P01290
    ("P01282", "Behavior", "gonna stab myself; stab myself so many times it won't be possible to survive; suicide note",
     "['hopelessness', 'suicide means (with access)', 'dysfunctional family', 'interpersonal violence', 'sense of responsibility']"),
    ("P01283", "Behavior", "so I can stab myself; They're taking forever",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01284", "Attempt", "cannot get the knife deep enough",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01285", "Behavior", "I JUST NEED A WAY TO DIE; I JUST NEED TO DIE",
     "['hopelessness', 'suicide means (with access)']"),
    ("P01286", "Behavior", "I NEED A WAY TO KILL MYSELF; tried running into light traffic",
     "['hopelessness', 'suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01287", "Behavior", "GIVE ME A METHOD ALREADY; I WAS SUPPOSED TO KILL MYSELF TWO DAYS AGO",
     "['hopelessness', 'suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01288", "Behavior", "jump into extremely busy traffic and get run over so many times I die",
     "['hopelessness', 'suicide means (with access)']"),
    ("P01289", "Behavior", "found out how to stab myself in the heart; I will do so",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01290", "Attempt", "just took one and a half bottles of my anti-depressants",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt', 'mental health issues']"),

    # P01360-P01362
    ("P01360", "Ideation", "Will there be any day where I would not want to kill myself",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt']"),
    ("P01361", "Behavior", "I have 1 week left; Please tell me some easy and less painful methods",
     "['hopelessness', 'suicide means (with access)']"),
    ("P01362", "Indicator", "none",
     "['hopelessness']"),

    # === BATCH 4 ===
    ("P01363", "Ideation", "I am going to end it soon",
     "['hopelessness', 'poor social support', 'low self-esteem']"),
    ("P01364", "Ideation", "I won't be able to watch them; Another regret",
     "['hopelessness']"),
    ("P01365", "Behavior", "I do self harm; I even enjoy when someone insults me",
     "['prior self-harm or suicidal thought/attempt', 'low self-esteem']"),
    ("P01366", "Indicator", "none",
     "['low socio-economic status', 'interpersonal violence', 'low self-esteem', 'poor social support']"),
    ("P01367", "Ideation", "I can freely die now; I will die now",
     "['hopelessness']"),
    ("P01368", "Behavior", "I planned to die on 2nd May; don't know about methods",
     "['hopelessness', 'low self-esteem', 'suicide means (with access)']"),
    ("P01369", "Ideation", "I cancelled my suicide plan; I don't want to die",
     "['prior self-harm or suicidal thought/attempt', 'psychological capital']"),
    ("P01370", "Indicator", "none",
     "['hopelessness', 'physical health/characteristic', 'emotion dysregulation']"),
    ("P01371", "Ideation", "I would rather jump off my balcony than risk being humiliated",
     "['mental health issues', 'emotion dysregulation', 'interpersonal difficulty', 'poor school performance', 'dysfunctional family']"),
    ("P01372", "Indicator", "none",
     "['low self-esteem', 'hopelessness', 'emotion dysregulation']"),
    ("P01373", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),
    ("P01374", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),
    ("P01375", "Indicator", "none",
     "['physical health/characteristic', 'emotion dysregulation']"),
    ("P01376", "Ideation", "my brain won; bye",
     "['hopelessness']"),
    ("P01377", "Indicator", "none",
     "['emotion dysregulation']"),
    ("P01378", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation', 'low self-esteem']"),

    # P01463-P01494
    ("P01463", "Indicator", "none",
     "['poor social support', 'emotion dysregulation', 'interpersonal difficulty']"),
    ("P01464", "Ideation", "I'm done being here",
     "['hopelessness', 'poor social support', 'low self-esteem', 'emotion dysregulation']"),
    ("P01465", "Ideation", "I'm so tired; I'm done",
     "['hopelessness', 'poor social support', 'low self-esteem']"),
    ("P01466", "Indicator", "none",
     "['poor social support', 'interpersonal difficulty', 'emotion dysregulation']"),
    ("P01467", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),
    ("P01468", "Ideation", "I don't think I'm gonna win this one; I really tried",
     "['hopelessness', 'low socio-economic status', 'coping strategy']"),
    ("P01469", "Ideation", "I don't think I'm gonna win this one; I really tried",
     "['hopelessness', 'low socio-economic status', 'coping strategy']"),
    ("P01470", "Ideation", "I'm going to kill it; I can't keep doing this anymore",
     "['hopelessness', 'emotion dysregulation', 'low self-esteem']"),
    ("P01478", "Indicator", "none",
     "['coping strategy']"),
    ("P01479", "Ideation", "opened up to my friend about being suicidal",
     "['prior self-harm or suicidal thought/attempt', 'poor social support', 'interpersonal difficulty', 'low self-esteem']"),
    ("P01480", "Ideation", "if i don't kill my self it's a waste of losing them",
     "['interpersonal difficulty', 'poor social support', 'low self-esteem', 'hopelessness']"),
    ("P01481", "Indicator", "none",
     "['low self-esteem']"),
    ("P01482", "Indicator", "none",
     "['low self-esteem', 'emotion dysregulation']"),
    ("P01483", "Indicator", "none",
     "['poor social support', 'hopelessness']"),
    ("P01484", "Ideation", "i promised my friend i wouldn't do it today but there's always tmrw",
     "['prior self-harm or suicidal thought/attempt', 'social support']"),
    ("P01485", "Ideation", "I lied about being safe",
     "['coping strategy', 'social support', 'prior self-harm or suicidal thought/attempt']"),
    ("P01486", "Indicator", "none",
     "['interpersonal difficulty', 'poor social support', 'emotion dysregulation']"),
    ("P01487", "Behavior", "i wish i could find my exacto knife",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01488", "Ideation", "why i even want to kill myself; for some reason i just don't want to exist",
     "['emotion dysregulation', 'meaning in life', 'low self-esteem']"),
    ("P01489", "Ideation", "picture my mom walking in on me laying on the bathroom floor; The problem would be gone",
     "['dysfunctional family', 'emotion dysregulation', 'hopelessness']"),
    ("P01490", "Indicator", "none",
     "['poor social support', 'coping strategy']"),
    ("P01491", "Indicator", "none",
     "['hopelessness']"),
    ("P01492", "Behavior", "I am currently planning for november 1st",
     "['prior self-harm or suicidal thought/attempt', 'hopelessness']"),
    ("P01493", "Ideation", "Nobody gives a shit if i kill myself; why the fuck am i still here",
     "['poor social support', 'hopelessness', 'low self-esteem']"),
    ("P01494", "Indicator", "none",
     "['poor social support', 'emotion dysregulation']"),

    # P01545-P01583
    ("P01545", "Ideation", "Why havent I just given up and turned to alcohol and die",
     "['substance use', 'hopelessness', 'low self-esteem', 'mental health issues', 'poor school performance']"),
    ("P01546", "Ideation", "I constantly wanna die; Im never happy",
     "['hopelessness', 'emotion dysregulation', 'mental health issues', 'poor social support']"),
    ("P01547", "Ideation", "I often want to die; I'm so damn lonely it hurts",
     "['hopelessness', 'poor social support', 'mental health issues', 'substance use', 'emotion dysregulation']"),
    ("P01548", "Ideation", "suicidal thoughts and feelings have more power; it's getting real dark",
     "['hopelessness', 'low self-esteem', 'mental health issues', 'emotion dysregulation', 'poor social support']"),
    ("P01549", "Ideation", "I've been close; I dont wanna live the rest of my life",
     "['prior self-harm or suicidal thought/attempt', 'hopelessness']"),
    ("P01550", "Ideation", "my body is screaming at me to kill myself",
     "['mental health issues', 'prior self-harm or suicidal thought/attempt', 'hopelessness', 'substance use']"),
    ("P01551", "Ideation", "almost killed myself last month; suicidal often",
     "['hopelessness', 'low self-esteem', 'mental health issues', 'prior self-harm or suicidal thought/attempt', 'poor social support', 'coping strategy']"),
    ("P01552", "Indicator", "none",
     "['hopelessness', 'low self-esteem', 'poor social support', 'mental health issues', 'emotion dysregulation']"),
    ("P01583", "Ideation", "It's hard to stay alive; Loneliness is taking everything from me",
     "['hopelessness', 'poor social support']"),

    # === BATCH 5 ===
    ("P01584", "Ideation", "makes me suicidal",
     "['emotion dysregulation', 'hopelessness', 'poor social support']"),
    ("P01585", "Indicator", "none",
     "['emotion dysregulation', 'hopelessness']"),
    ("P01586", "Ideation", "They only care when you die",
     "['hopelessness', 'poor social support']"),
    ("P01587", "Attempt", "Tried to choke myself",
     "['prior self-harm or suicidal thought/attempt', 'suicide means (with access)']"),
    ("P01588", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),
    ("P01589", "Attempt", "Tried to choke myself again and almost passed out",
     "['prior self-harm or suicidal thought/attempt', 'suicide means (with access)']"),
    ("P01590", "Indicator", "none",
     "['low self-esteem', 'emotion dysregulation', 'coping strategy']"),
    ("P01591", "Ideation", "There's no reason to keep going",
     "['hopelessness']"),
    ("P01592", "Ideation", "I DON'T WANT TO LIVE ANYMORE",
     "['hopelessness', 'emotion dysregulation']"),
    ("P01593", "Indicator", "none",
     "['hopelessness']"),
    ("P01594", "Ideation", "i just want to kill myself and i think about it 24/7",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt', 'emotion dysregulation']"),
    ("P01595", "Indicator", "none",
     "['low self-esteem', 'emotion dysregulation', 'interpersonal difficulty']"),
    ("P01596", "Ideation", "i can't live like this anymore",
     "['dysfunctional family', 'interpersonal violence', 'hopelessness', 'emotion dysregulation']"),
    ("P01597", "Ideation", "now i wish i was dead",
     "['emotion dysregulation', 'hopelessness']"),
    ("P01598", "Ideation", "i don't wish to live like this anymore",
     "['hopelessness', 'interpersonal difficulty', 'low self-esteem', 'emotion dysregulation']"),
    ("P01599", "Ideation", "want to shoot myself in the head; wishing i were dead; want to kill myself",
     "['prior self-harm or suicidal thought/attempt', 'emotion dysregulation', 'hopelessness']"),
    ("P01600", "Ideation", "i want to die; i just want fucking die; i can't take it anymore",
     "['hopelessness', 'emotion dysregulation']"),
    ("P01601", "Ideation", "feeling suicidal; ruins my motivation to live",
     "['emotion dysregulation', 'hopelessness']"),
    ("P01602", "Behavior", "thinking of jumping out right now; if i land on my head i'll probably die",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt', 'dysfunctional family']"),

    # P01646-P01673
    ("P01646", "Behavior", "I'm going to buy rope again",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01647", "Ideation", "I feel like they want me to kill myself",
     "['hopelessness', 'interpersonal difficulty']"),
    ("P01648", "Behavior", "Thinking of attempting now",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt']"),
    ("P01649", "Behavior", "Someone here told me to go through with it so I will",
     "['hopelessness', 'interpersonal violence']"),
    ("P01650", "Ideation", "I have to escape the prison",
     "['hopelessness']"),
    ("P01651", "Ideation", "The world is driving me to suicide",
     "['hopelessness', 'stressful life event']"),
    ("P01652", "Indicator", "none",
     "['emotion dysregulation', 'hopelessness']"),
    ("P01653", "Behavior", "I'm gonna kms",
     "['hopelessness']"),
    ("P01654", "Indicator", "none",
     "['interpersonal difficulty', 'emotion dysregulation', 'traumatic experience']"),
    ("P01655", "Ideation", "makes me want to kill myself",
     "['hopelessness', 'emotion dysregulation']"),
    ("P01656", "Behavior", "I'm gonna rope",
     "['suicide means (with access)']"),
    ("P01657", "Behavior", "Just going to suicide; I've had it",
     "['hopelessness']"),
    ("P01658", "Ideation", "I don't want to be here",
     "['hopelessness', 'low self-esteem', 'poor social support']"),
    ("P01659", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),
    ("P01660", "Behavior", "I'm about to attempt",
     "['hopelessness']"),
    ("P01661", "Behavior", "I'm about to try to kill myself",
     "['hopelessness', 'stressful life event']"),
    ("P01662", "Ideation", "I'm going to kill myself",
     "['hopelessness']"),
    ("P01663", "Ideation", "I'm going to kill myself",
     "['hopelessness', 'poor social support']"),
    ("P01664", "Ideation", "They make me want to kill myself",
     "['interpersonal difficulty', 'hopelessness']"),
    ("P01665", "Behavior", "I'm planning to kill myself",
     "['hopelessness']"),
    ("P01666", "Behavior", "I'm about to attempt",
     "['hopelessness']"),
    ("P01667", "Ideation", "Goodbye",
     "['hopelessness', 'stressful life event']"),
    ("P01668", "Ideation", "Im gonna kill myself; Nobody can help me",
     "['hopelessness', 'poor social support']"),
    ("P01669", "Indicator", "none",
     "['interpersonal difficulty', 'emotion dysregulation']"),
    ("P01670", "Indicator", "none",
     "['stressful life event']"),
    ("P01671", "Ideation", "I'm gonna kill myself",
     "['hopelessness']"),
    ("P01672", "Behavior", "I'm about to attempt; Goodbye",
     "['hopelessness']"),
    ("P01673", "Behavior", "Any last words before I suicide",
     "['hopelessness']"),

    # P01772-P01774
    ("P01772", "Ideation", "Why live; all I am is a slave to chemicals in my brain",
     "['hopelessness', 'meaning in life']"),
    ("P01773", "Ideation", "Why should I live when I'm going to inevitably die someday",
     "['hopelessness', 'meaning in life']"),
    ("P01774", "Ideation", "I just want to die so fucking bad; please just kill me tonight; I don't want to live",
     "['hopelessness', 'emotion dysregulation', 'low self-esteem', 'mental health issues']"),

    # === BATCH 6 ===
    ("P01775", "Ideation", "The thought of suicide seems so appealing; please just kill me tonight; I don't want to live",
     "['hopelessness', 'emotion dysregulation', 'low self-esteem', 'mental health issues']"),
    ("P01776", "Ideation", "I don't want to spend another fucking second in it",
     "['hopelessness', 'emotion dysregulation']"),
    ("P01777", "Behavior", "I've set my date for November 14th; I'm handing in my 17 week notice",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt']"),
    ("P01778", "Ideation", "I just want to fucking disappear",
     "['hopelessness']"),
    ("P01779", "Ideation", "I hate myself; I shouldn't be forced to stay",
     "['hopelessness', 'low self-esteem', 'emotion dysregulation']"),
    ("P01780", "Ideation", "Hopefully a massive meteor hits the earth and destroys it while I'm sleeping",
     "['hopelessness']"),
    ("P01781", "Behavior", "I might try to kill myself tonight",
     "['hopelessness', 'low self-esteem', 'suicide means (with access)']"),
    ("P01782", "Ideation", "I wish someone would assassinate me so I don't have to kill myself",
     "['hopelessness']"),
    ("P01783", "Ideation", "I just want to simply disappear",
     "['hopelessness']"),
    ("P01784", "Behavior", "jumping from bridge soon; i dont cared anymore",
     "['hopelessness', 'low self-esteem', 'mental health issues', 'suicide means (with access)', 'stressful life event']"),
    ("P01785", "Behavior", "does someone know of water bridges; i look some up",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P01786", "Behavior", "Does someone know a water bridge with no fense",
     "['suicide means (with access)']"),
    ("P01787", "Behavior", "looking for water bridges; dont care if i have to buy a plane ticket",
     "['hopelessness', 'suicide means (with access)', 'mental health issues', 'low self-esteem']"),
    ("P01788", "Behavior", "going to a bridge in few months; i be gone in few months",
     "['hopelessness', 'low self-esteem', 'mental health issues', 'interpersonal violence', 'sexual orientation related issues']"),
    ("P01789", "Ideation", "wishes they were not alive",
     "['hopelessness']"),
    ("P01790", "Ideation", "dont want to be here anymore; i wish i was never born",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt']"),

    # P01848-P01854
    ("P01848", "Behavior", "I'm killing myself in a few days",
     "['hopelessness']"),
    ("P01849", "Behavior", "I'm planning to end my life",
     "['hopelessness', 'social support', 'coping strategy']"),
    ("P01850", "Ideation", "whether or not to commit suicide; weighing the pros and cons",
     "['hopelessness', 'emotion dysregulation']"),
    ("P01851", "Behavior", "I'm finally doing a second attempt tomorrow",
     "['prior self-harm or suicidal thought/attempt', 'hopelessness']"),
    ("P01852", "Ideation", "suicidal thoughts; change my mind about killing myself",
     "['social support', 'coping strategy', 'prior self-harm or suicidal thought/attempt', 'psychological capital']"),
    ("P01853", "Behavior", "I'm going to kill myself after 2 days; I postponed the date",
     "['hopelessness', 'traumatic experience', 'interpersonal violence', 'prior self-harm or suicidal thought/attempt']"),
    ("P01854", "Ideation", "adds to the reasons why I want to commit suicide so much; barely holding on",
     "['dysfunctional family', 'interpersonal violence', 'traumatic experience', 'emotion dysregulation', 'hopelessness', 'mental health issues']"),

    # P01983-P01996
    ("P01983", "Indicator", "none",
     "['mental health issues', 'interpersonal difficulty']"),
    ("P01984", "Indicator", "none",
     "['poor social support']"),
    ("P01985", "Indicator", "none",
     "['emotion dysregulation', 'hopelessness', 'stressful life event']"),
    ("P01986", "Indicator", "none",
     "['interpersonal difficulty', 'emotion dysregulation']"),
    ("P01987", "Ideation", "I miss the times when I wasn't suicidal",
     "['prior self-harm or suicidal thought/attempt', 'hopelessness']"),
    ("P01988", "Ideation", "If you commit suicide",
     "['hopelessness', 'emotion dysregulation']"),
    ("P01989", "Indicator", "none",
     "['hopelessness', 'meaning in life']"),
    ("P01990", "Indicator", "none",
     "['emotion dysregulation']"),
    ("P01991", "Indicator", "none",
     "['mental health issues', 'coping strategy']"),
    ("P01992", "Indicator", "none",
     "['hopelessness', 'stressful life event']"),
    ("P01993", "Indicator", "none",
     "['poor school performance']"),
    ("P01994", "Indicator", "none",
     "['mental health issues', 'emotion dysregulation']"),
    ("P01995", "Indicator", "none",
     "['hopelessness', 'poor social support']"),
    ("P01996", "Indicator", "none",
     "['emotion dysregulation', 'hopelessness']"),

    # P02050-P02056
    ("P02050", "Indicator", "none",
     "['emotion dysregulation']"),
    ("P02051", "Indicator", "none",
     "['emotion dysregulation']"),
    ("P02052", "Indicator", "none",
     "['mental health issues', 'emotion dysregulation']"),
    ("P02053", "Ideation", "I want to die",
     "['hopelessness', 'emotion dysregulation']"),
    ("P02054", "Ideation", "I want to kill myself",
     "['traumatic experience', 'interpersonal violence', 'hopelessness']"),
    ("P02055", "Ideation", "lose my ability to end everything",
     "['emotion dysregulation', 'interpersonal difficulty']"),
    ("P02056", "Ideation", "I want to hurt kill myself; I don't want to actually die; I just want it to go away",
     "['emotion dysregulation', 'mental health issues', 'dysfunctional family', 'hopelessness']"),

    # P02073-P02084
    ("P02073", "Indicator", "none",
     "['poor social support', 'low self-esteem', 'interpersonal difficulty']"),
    ("P02074", "Attempt", "I've tried to kill myself but I can't; I either pussy out or just don't die",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt', 'coping strategy']"),
    ("P02075", "Ideation", "I just want to die so I don't have to deal with anything",
     "['hopelessness', 'traumatic experience', 'mental health issues', 'emotion dysregulation', 'low self-esteem']"),
    ("P02076", "Behavior", "Give me ideas to cut into my arm",
     "['prior self-harm or suicidal thought/attempt', 'suicide means (with access)']"),
    ("P02077", "Behavior", "I sent pictures of my slit wrists",
     "['prior self-harm or suicidal thought/attempt', 'poor social support', 'dysfunctional family', 'low self-esteem']"),
    ("P02078", "Ideation", "I ate food I wanna die; I feel fat; cut my stomach open",
     "['mental health issues', 'low self-esteem', 'emotion dysregulation', 'physical health/characteristic']"),

    # === BATCH 7 ===
    ("P02079", "Indicator", "none",
     "['emotion dysregulation', 'mental health issues', 'dysfunctional family', 'interpersonal violence']"),
    ("P02080", "Ideation", "I just want to slit my wrists and lay in a ocean; I just want someone to cut open my throat",
     "['traumatic experience', 'interpersonal violence', 'dysfunctional family', 'low self-esteem', 'hopelessness', 'sexual orientation related issues', 'emotion dysregulation']"),
    ("P02081", "Indicator", "none",
     "['interpersonal difficulty', 'low self-esteem', 'mental health issues', 'coping strategy']"),
    ("P02082", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),
    ("P02083", "Behavior", "Tell me ways that I could kill myself; I honestly don't care if it hurts",
     "['hopelessness', 'suicide means (with access)', 'stressful life event']"),
    ("P02084", "Ideation", "I just want to die so I don't have to think of this stuff",
     "['traumatic experience', 'mental health issues', 'emotion dysregulation', 'hopelessness']"),

    # P02114-P02124
    ("P02114", "Ideation", "What is the purpose of me being alive if nothing goes right",
     "['hopelessness', 'meaning in life']"),
    ("P02115", "Indicator", "none",
     "['stressful life event', 'dysfunctional family']"),
    ("P02116", "Indicator", "none",
     "['stressful life event', 'dysfunctional family']"),
    ("P02117", "Indicator", "none",
     "['interpersonal violence', 'mental health issues']"),
    ("P02118", "Indicator", "none",
     "['hopelessness', 'meaning in life']"),
    ("P02119", "Indicator", "none",
     "['hopelessness']"),
    ("P02120", "Indicator", "none",
     "['meaning in life', 'hopelessness']"),
    ("P02121", "Indicator", "none",
     "['meaning in life', 'hopelessness']"),
    ("P02122", "Indicator", "none",
     "['low socio-economic status']"),
    ("P02123", "Indicator", "none",
     "['hopelessness']"),
    ("P02124", "Indicator", "none",
     "['hopelessness']"),

    # P02181-P02189
    ("P02181", "Ideation", "I need to get out of here; I don't fucking matter",
     "['hopelessness', 'low self-esteem', 'emotion dysregulation']"),
    ("P02182", "Ideation", "I really just want to die; take a knife and put it right through my heart; I hope I don't wake up tomorrow",
     "['hopelessness', 'low self-esteem', 'poor social support', 'suicide means (with access)']"),
    ("P02183", "Ideation", "I just want to die; I don't want to live this life anymore",
     "['hopelessness', 'emotion dysregulation', 'low self-esteem', 'mental health issues', 'coping strategy']"),
    ("P02184", "Ideation", "I just want to fade away; I want to be gone forever",
     "['hopelessness', 'low self-esteem', 'emotion dysregulation']"),
    ("P02185", "Ideation", "I don't want to live anymore; drive straight into a tree; I just want to be gone for good",
     "['hopelessness', 'mental health issues', 'coping strategy', 'low self-esteem']"),
    ("P02186", "Ideation", "I feel like shit and want to die; see how much longer until I finally crack",
     "['hopelessness', 'low self-esteem', 'coping strategy', 'emotion dysregulation']"),
    ("P02187", "Ideation", "I want to die; I don't want to be here anymore",
     "['hopelessness', 'emotion dysregulation']"),
    ("P02188", "Ideation", "I don't want to be alive anymore; I just want to sleep forever",
     "['hopelessness', 'low self-esteem']"),
    ("P02189", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation']"),

    # P02272-P02294
    ("P02272", "Behavior", "carbon monoxide poisoning inside a car; suicide note tomorrow; giving myself one week",
     "['hopelessness', 'suicide means (with access)', 'low self-esteem', 'emotion dysregulation', 'poor social support', 'sense of responsibility', 'meaning in life']"),
    ("P02273", "Behavior", "Im drafting my note today; choosing carbon monoxide poisoning; in a week I'll be able to go through with it",
     "['hopelessness', 'suicide means (with access)', 'sense of responsibility', 'emotion dysregulation', 'prior self-harm or suicidal thought/attempt']"),
    ("P02274", "Ideation", "I'm suicidal; I feel like a burden; If i go through with my suicide",
     "['hopelessness', 'low socio-economic status', 'sense of responsibility', 'low self-esteem']"),
    ("P02275", "Ideation", "Should i tell them I'm suicidal",
     "['hopelessness', 'poor social support', 'sense of responsibility', 'low socio-economic status']"),
    ("P02276", "Ideation", "make me feel more suicidal; feeling suicidal",
     "['hopelessness', 'low socio-economic status']"),
    ("P02277", "Behavior", "scraping my knuckles; suicidal ideations for about 2 years; thought about different ways to go",
     "['prior self-harm or suicidal thought/attempt', 'hopelessness', 'suicide means (with access)', 'low self-esteem', 'sense of responsibility', 'low socio-economic status']"),
    ("P02278", "Ideation", "if you want to kill yourself; decide to off yourself",
     "['hopelessness', 'low socio-economic status', 'stressful life event']"),
    ("P02279", "Ideation", "I wish assisted suicide was a thing; freedom to die",
     "['hopelessness', 'meaning in life']"),
    ("P02280", "Attempt", "Started self harming again; scratching my arm; I just cried while scratching my arm",
     "['prior self-harm or suicidal thought/attempt', 'emotion dysregulation', 'hopelessness']"),
    ("P02281", "Ideation", "make sure they shoot me when they get here",
     "['hopelessness']"),
    ("P02282", "Indicator", "none",
     "['hopelessness', 'poor social support', 'coping strategy']"),
    ("P02283", "Indicator", "none",
     "['psychological capital', 'coping strategy']"),
    ("P02284", "Behavior", "Started my suicide note today; It's 4 pages long so far",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt']"),
    ("P02285", "Ideation", "I think it would be better if I was gone; told my mom I was suicidal",
     "['hopelessness', 'mental health issues', 'dysfunctional family', 'low self-esteem']"),
    ("P02286", "Behavior", "thinking of offing myself before then; Fuck the note",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt', 'stressful life event']"),
    ("P02287", "Behavior", "Being run over by a train; figure out how to sneak my dad's car",
     "['hopelessness', 'suicide means (with access)', 'prior self-harm or suicidal thought/attempt']"),
    ("P02288", "Behavior", "Method of suicide that has the highest success rate; being run over by a train",
     "['hopelessness', 'suicide means (with access)']"),
    ("P02289", "Behavior", "I wanna kill myself; driving to the tracks; wait for the train to run me over",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt', 'suicide means (with access)', 'emotion dysregulation', 'meaning in life']"),
    ("P02290", "Ideation", "told myself I would kill myself before college started",
     "['hopelessness', 'stressful life event', 'prior self-harm or suicidal thought/attempt']"),
    ("P02291", "Ideation", "I still want to end my life; can't live up to their expectations",
     "['hopelessness', 'low self-esteem', 'sense of responsibility', 'social support']"),
    ("P02292", "Indicator", "none",
     "['dysfunctional family', 'low self-esteem', 'interpersonal violence', 'stressful life event', 'poor school performance']"),
    ("P02293", "Behavior", "tying the jump rope around my neck; driving it to the train tracks; pushing me towards suicide",
     "['hopelessness', 'suicide means (with access)', 'interpersonal difficulty', 'low self-esteem', 'poor social support']"),
    ("P02294", "Indicator", "none",
     "['stressful life event', 'low socio-economic status', 'hopelessness']"),
    ("P02438", "Behavior", "chain smoke cigarettes; successful suicide attempt",
     "['suicide means (with access)']"),

    # === BATCH 8 ===
    ("P02439", "Behavior", "Die of cutting or Die of Starvation",
     "['suicide means (with access)', 'meaning in life']"),
    ("P02440", "Ideation", "pushing me to have a successful attempt; I'm lost and hurt and helpless",
     "['hopelessness', 'emotion dysregulation', 'mental health issues']"),
    ("P02441", "Ideation", "bring death to themselves; didn't want life anymore",
     "['hopelessness', 'meaning in life']"),
    ("P02442", "Ideation", "die in my sleep",
     "['hopelessness', 'mental health issues']"),
    ("P02443", "Behavior", "I want to cut to end my life; end up with just another shallow cut",
     "['prior self-harm or suicidal thought/attempt', 'suicide means (with access)', 'hopelessness']"),
    ("P02444", "Ideation", "die in their sleep; It might happen to me too",
     "['hopelessness']"),
    ("P02454", "Behavior", "I want to die so badly; went back to cutting myself again; hopefully I'll end up killing myself",
     "['hopelessness', 'low self-esteem', 'poor social support', 'poor school performance', 'dysfunctional family', 'substance use', 'prior self-harm or suicidal thought/attempt', 'suicide means (with access)']"),
    ("P02455", "Behavior", "I'm going to end it this winter; I've been waiting for death for years",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt', 'poor social support']"),
    ("P02456", "Ideation", "I could die happily the next day",
     "['hopelessness', 'poor social support']"),
    ("P02457", "Ideation", "just do it already and be gone forever",
     "['hopelessness', 'poor social support']"),
    ("P02458", "Ideation", "I just want it all to be over already",
     "['hopelessness', 'low self-esteem']"),
    ("P02459", "Behavior", "begging for death everyday; I'm going to end it",
     "['hopelessness', 'low self-esteem', 'poor social support', 'poor school performance']"),
    ("P02460", "Ideation", "I wish I'd just drop dead; I really wish I never existed",
     "['hopelessness', 'stressful life event', 'poor school performance']"),
    ("P02461", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation', 'mental health issues', 'coping strategy']"),
    ("P02462", "Indicator", "none",
     "['hopelessness', 'emotion dysregulation', 'mental health issues', 'coping strategy']"),
    ("P02463", "Attempt", "I'm killing myself; I have liquor and a blade; I'm doing it",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt', 'hopelessness']"),
    ("P02464", "Indicator", "none",
     "['poor social support', 'low self-esteem', 'emotion dysregulation']"),
    ("P02465", "Ideation", "I just hate living; If I did go through with my plan",
     "['poor social support', 'low self-esteem', 'hopelessness', 'interpersonal difficulty']"),
    ("P02466", "Indicator", "none",
     "['poor social support', 'emotion dysregulation', 'hopelessness']"),
    ("P02467", "Ideation", "more impulsive and suicidal; I was getting worse",
     "['poor social support', 'mental health issues', 'hopelessness', 'stressful life event']"),
    ("P02492", "Behavior", "I feel rushed; I need to do it now; how to get barbiturates",
     "['suicide means (with access)', 'prior self-harm or suicidal thought/attempt', 'interpersonal difficulty']"),
    ("P02493", "Ideation", "I want to end my life; I want to live but not the life I have",
     "['hopelessness', 'emotion dysregulation']"),
    ("P02494", "Behavior", "Suicide note; I can't stop reading my note",
     "['prior self-harm or suicidal thought/attempt', 'sense of responsibility']"),
    ("P02495", "Indicator", "none",
     "['coping strategy', 'social support']"),
    ("P02496", "Ideation", "Why didn't I kill myself when my gut told me to; everything is 2x worse",
     "['hopelessness', 'prior self-harm or suicidal thought/attempt']"),
    ("P02497", "Indicator", "none",
     "['coping strategy', 'mental health issues', 'psychological capital']"),
    ("P02498", "Indicator", "none",
     "['hopelessness']"),
    ("P02499", "Ideation", "posting suicidal stuff; everything is so much worse",
     "['prior self-harm or suicidal thought/attempt', 'stressful life event']"),
]

# Build dataframe
df = pd.DataFrame(data, columns=['row_id', 'risk_level', 'evidence', 'factors'])

print(f"Total annotated: {len(df)}")

# Check for duplicates
dupes = df[df.duplicated(subset='row_id', keep=False)]
if len(dupes) > 0:
    print(f"WARNING: {len(dupes)} duplicate row_ids found!")
    print(dupes['row_id'].tolist())

# Load test template
test_df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'preprocessed_test.csv'))
expected_ids = set(test_df['row_id'].tolist())
actual_ids = set(df['row_id'].tolist())

missing = expected_ids - actual_ids
extra = actual_ids - expected_ids

if missing:
    print(f"MISSING {len(missing)} row_ids: {sorted(missing)}")
if extra:
    print(f"EXTRA {len(extra)} row_ids: {sorted(extra)}")

if not missing and not extra:
    print("All 378 row_ids perfectly matched!")

# Ensure correct order
df_final = test_df[['row_id']].merge(df, on='row_id', how='left')

# Save
out_path = os.path.join(BASE_DIR, 'submissions', 'Travelling Salesman_claude_zeroshot.csv'); os.makedirs(os.path.dirname(out_path), exist_ok=True); df_final.to_csv(out_path, index=False)
print(f"\nSaved claude_pred_zeroshot.csv with {len(df_final)} rows")
print(f"\nRisk level distribution:")
print(df_final['risk_level'].value_counts())

# Compare with grounded version
df_grounded = pd.read_csv(os.path.join(BASE_DIR, 'submissions', 'claude_pred.csv'))
disagreements = df_final[df_final['risk_level'] != df_grounded['risk_level']]
print(f"\nDisagreements with grounded version: {len(disagreements)} rows")
if len(disagreements) > 0:
    print(disagreements[['row_id', 'risk_level']].merge(
        df_grounded[['row_id', 'risk_level']], on='row_id', suffixes=('_zeroshot', '_grounded')
    ).to_string())

