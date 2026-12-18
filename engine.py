"""Pet portrait prompt templates. Do not change without rebuilding the prompt cache."""

SIZE = 768
AGES = {
    "cat": {
        1: "a four-week-old kitten with tiny upright ears, a round head and a short muzzle",
        2: "a tiny fluffy eight-week-old baby kitten with huge round curious eyes, a very short muzzle, a little body and tiny paws",
        5: "a five-month-old juvenile kitten with a slender build, longer legs and prominent ears",
    },
    "dog": {
        1: "a four-week-old puppy with open eyes, a round forehead and a tiny soft muzzle",
        2: "a tiny chubby eight-week-old baby puppy with wide curious eyes, velvety soft fur, a shorter muzzle and chubby little paws",
        5: "a five-month-old adolescent puppy with a growing muzzle, lanky legs and big paws",
    },
}


def portrait_prompt(species: str, months: int) -> str:
    return (
        f"Edit this photograph to show the very same {species} as {AGES[species][months]}. "
        "Show a wider view. Make it visibly much smaller than in the source, with an oversized baby head, small body and short legs, natural for its breed and age. "
        "Match the original coat colors and the exact placement and left-right orientation "
        "of any distinctive markings on the face, ears, chest and paws. Preserve nose "
        "pigmentation, eye color and expression. Retain the original "
        "surroundings and light. A single candid real-life photograph of one pet, "
        "sharp eyes, fine individual hairs, realistic proportions and subtle shadows."
    )
