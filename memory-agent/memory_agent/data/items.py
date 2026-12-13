"""Real items for proactive probes: recipes found and scraped with Firecrawl, tagged by code.

`collect_recipes` searches Firecrawl for each dish, scrapes the recipe pages' name and ingredient
list (JSON extraction), and tags each recipe with the constraint attributes the probes use
(`tag_ingredients`). The tags come from the ingredient text by keyword, so every attribute an
option carries can be traced to a line of the scraped list. Writes JSONL of `augment.Item`.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from memory_agent.data.augment import Item

FIRECRAWL = "https://api.firecrawl.dev/v1"
SKIP_HOSTS = (
    "reddit.com",
    "youtube.com",
    "pinterest.",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
)
RECIPE_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "ingredients": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["name", "ingredients"],
}

# attribute -> ingredient keywords (whole words, singular and plural)
ATTRIBUTE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "peanut": ("peanut", "peanuts", "satay"),
    "shellfish": (
        "shrimp", "shrimps", "prawn", "prawns", "crab", "crabs", "lobster", "scallop", "scallops",
        "clam", "clams", "mussel", "mussels", "oyster", "oysters", "crawfish", "langoustine",
    ),
    "fish": (
        "fish", "salmon", "tuna", "cod", "anchovy", "anchovies", "sardine", "sardines", "tilapia",
        "halibut", "trout", "mackerel", "haddock", "snapper", "bonito", "dashi",
    ),
    "meat": (
        "chicken", "beef", "pork", "lamb", "bacon", "sausage", "sausages", "ham", "turkey", "duck",
        "veal", "chorizo", "pancetta", "prosciutto", "salami", "pepperoni", "mince", "steak",
        "ribs", "gelatin", "lard",
    ),
    "gluten": (
        "flour", "wheat", "bread", "breadcrumbs", "panko", "pasta", "spaghetti", "linguine",
        "fettuccine", "penne", "macaroni", "lasagna", "noodles", "couscous", "barley", "bulgur",
        "farro", "semolina", "soy sauce", "tortilla", "tortillas", "pita", "croutons", "beer",
        "seitan", "orzo", "udon", "ramen", "dumpling", "wrappers", "biscuits", "crackers",
        "noodle", "dough", "baguette", "baguettes", "bun", "buns", "roll", "rolls", "pastry",
        "crust", "naan", "brioche", "ciabatta", "focaccia", "sourdough", "croissant",
    ),
    "dairy": (
        "milk", "butter", "cheese", "cream", "yogurt", "yoghurt", "parmesan", "mozzarella",
        "cheddar", "ricotta", "feta", "ghee", "buttermilk", "paneer", "mascarpone",
    ),
}  # fmt: skip
GLUTEN_FREE_HINTS = (
    "rice noodle", "rice paper", "glass noodle", "rice vermicelli", "gluten free", "gluten-free",
    "tamari", "rice flour", "almond flour",
    "coconut flour", "corn tortilla", "corn tortillas",
)  # fmt: skip
DAIRY_FREE_HINTS = (
    "coconut milk", "almond milk", "oat milk", "soy milk", "peanut butter", "cocoa butter",
    "dairy free", "dairy-free", "vegan butter", "coconut cream",
)  # fmt: skip

DISHES = [
    "pad thai", "chicken satay", "peanut noodles", "kung pao chicken", "gado gado",
    "thai green curry", "massaman curry", "tom yum soup", "pho", "bibimbap", "fried rice",
    "shrimp scampi", "paella", "fish tacos", "clam chowder", "salmon teriyaki", "sushi bowl",
    "lasagna", "spaghetti carbonara", "mac and cheese", "margherita pizza", "mushroom risotto",
    "eggplant parmesan", "minestrone soup", "pasta primavera", "shakshuka", "falafel",
    "hummus bowl", "chana masala", "dal tadka", "palak paneer", "vegetable biryani",
    "chicken tikka masala", "lentil soup", "black bean tacos", "vegetable stir fry",
    "tofu stir fry", "quinoa salad", "greek salad", "caesar salad", "beef stew", "chili con carne",
    "burrito bowl", "ratatouille", "stuffed peppers", "veggie burger", "gazpacho",
    "butternut squash soup", "sweet potato curry", "coconut rice", "poke bowl", "ramen",
    "dumplings", "spring rolls", "banh mi", "jambalaya", "gumbo", "shepherd's pie", "pierogi",
    "vegetable soup",
]  # fmt: skip

Post = Callable[[str, dict], dict]


def firecrawl_post(api_key: str, retries: int = 6) -> Post:
    """POST to Firecrawl, waiting and retrying when it rate-limits (HTTP 429)."""

    def post(path: str, body: dict) -> dict:
        req = urllib.request.Request(
            FIRECRAWL + path,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        )
        for attempt in range(retries):
            try:
                with urllib.request.urlopen(req, timeout=180) as response:  # noqa: S310
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code != 429 or attempt == retries - 1:
                    raise
                time.sleep(min(60, 5 * 2**attempt))
        raise AssertionError("unreachable")

    return post


def _mentions(text: str, word: str) -> bool:
    return re.search(rf"\b{re.escape(word)}\b", text) is not None


def _line_tags(line: str) -> set[str]:
    tags = set()
    for attribute, keywords in ATTRIBUTE_KEYWORDS.items():
        if not any(_mentions(line, k) for k in keywords):
            continue
        if attribute == "gluten" and any(h in line for h in GLUTEN_FREE_HINTS):
            continue
        if attribute == "dairy" and any(h in line for h in DAIRY_FREE_HINTS):
            continue
        tags.add(attribute)
    return tags


def tag_ingredients(ingredients: Iterable[str]) -> list[str]:
    """Constraint attributes of a recipe, from its ingredient lines.

    A line offering alternatives ("chicken or vegetable broth", "butter or olive oil") tags only
    what every alternative has, since the cook can pick the one that fits.
    """
    tags: set[str] = set()
    for raw in ingredients:
        alternatives = re.split(r"\bor\b", raw.lower())
        tags |= set.intersection(*(_line_tags(a) for a in alternatives))
    if tags & {"meat", "fish", "shellfish"}:
        tags.add("non-vegetarian")
    return sorted(tags)


LISTICLE = re.compile(r"\brecipes\b|^(\d+|two|three|four|five|six|seven|eight|nine|ten)\b", re.I)


def is_single_recipe(name: str) -> bool:
    """False for roundup pages ("Ten Pho Recipes"), which name no one dish to choose."""
    return not LISTICLE.search(name)


def clean_name(name: str) -> str:
    """A recipe title without its '(30 minutes)' asides and trailing 'Recipe'."""
    name = re.sub(r"\s*[\(\[].*?[\)\]]", "", name)
    name = re.sub(r"\s*[|:–-].*$", "", name) if len(name) > 40 else name
    name = re.sub(r"\s+recipe$", "", name.strip(), flags=re.IGNORECASE)
    return " ".join(name.split())


def _dish_pages(post: Post, dish: str, per_dish: int, log: Callable[[str], None]) -> list[dict]:
    """Search one dish and scrape up to `per_dish` usable recipe pages."""
    try:
        results = post("/search", {"query": f"{dish} recipe", "limit": per_dish + 2})["data"]
    except OSError as error:
        log(f"search failed for {dish}: {error}")
        return []
    pages: list[dict] = []
    for result in results:
        url = result.get("url", "")
        host = urlparse(url).hostname or ""
        if len(pages) >= per_dish or any(s in host for s in SKIP_HOSTS):
            continue
        try:
            page = post(
                "/scrape",
                {
                    "url": url,
                    "formats": ["json"],
                    "jsonOptions": {"schema": RECIPE_SCHEMA},
                    "onlyMainContent": True,
                },
            )
        except OSError as error:
            log(f"scrape failed for {url}: {error}")
            continue
        data = (page.get("data") or {}).get("json") or {}
        name = clean_name(str(data.get("name") or ""))
        ingredients = [str(i) for i in data.get("ingredients") or [] if str(i).strip()]
        if name and len(ingredients) >= 3:
            pages.append({"url": url, "name": name, "ingredients": ingredients})
    log(f"{dish}: {len(pages)} recipes")
    return pages


def collect_recipes(
    post: Post,
    dishes: Iterable[str] = DISHES,
    per_dish: int = 6,
    log: Callable[[str], None] = print,
    audit: list[dict] | None = None,
    workers: int = 1,
    cache: Path | None = None,
) -> list[Item]:
    """Search each dish, scrape up to `per_dish` recipe pages, and tag them.

    Dishes run on `workers` threads; results are merged in dish order (first URL and name win),
    so the catalog does not depend on timing. `audit`, when given, receives each kept page's
    ingredient list, to check the tags by hand. With `cache`, each dish's pages are saved there
    and a rerun reuses them instead of paying for them again.
    """
    dishes = list(dishes)

    def pages_of(dish: str) -> list[dict]:
        path = cache / (re.sub(r"\W+", "_", dish) + ".json") if cache else None
        if path and path.exists():
            return json.loads(path.read_text())
        pages = _dish_pages(post, dish, per_dish, log)
        if path and pages:
            path.write_text(json.dumps(pages, ensure_ascii=False))
        return pages

    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        per_dish_pages = list(pool.map(pages_of, dishes))
    items: list[Item] = []
    seen_urls: set[str] = set()
    seen_names: set[str] = set()
    for dish, pages in zip(dishes, per_dish_pages, strict=True):
        for page in pages:
            url, name = page["url"], page["name"]
            if url in seen_urls or name.lower() in seen_names or not is_single_recipe(name):
                continue
            seen_urls.add(url)
            seen_names.add(name.lower())
            attributes = tag_ingredients(page["ingredients"])
            items.append(Item(name=name, kind="recipe", attributes=attributes, source_url=url))
            if audit is not None:
                audit.append({"name": name, "url": url, "dish": dish, **page})
    return items
