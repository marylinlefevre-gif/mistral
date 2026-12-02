import csv
import io
import math
import statistics
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field
from mistralai import agents

MAX_CSV_CHARS = 2_000_000
MAX_FILTER_LIMIT = 200
MAX_AGGREGATE_GROUPS = 500

_SESSIONS: dict[str, dict[str, Any]] = {}


def _session_key(ctx: agents.ToolCallbackContext) -> str:
    return ctx.session.id


def _get_dataset(ctx: agents.ToolCallbackContext) -> dict[str, Any]:
    key = _session_key(ctx)
    if key not in _SESSIONS:
        raise agents.ToolError(
            "Aucun fichier CSV n'est chargé dans cette session. "
            "Demandez d'abord à l'utilisateur son lien Google Drive, récupérez le fichier "
            "avec les outils du connecteur google_drive_mcp, puis appelez load_csv."
        )
    return _SESSIONS[key]


def _to_number(value: str) -> float | None:
    text = value.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    try:
        return float(text.replace(",", "."))
    except ValueError:
        return None


def _column_values(rows: list[dict[str, str]], column: str) -> list[str]:
    return [row.get(column, "") for row in rows]


def _infer_type(values: list[str]) -> str:
    non_empty = [v for v in values if v.strip() != ""]
    if not non_empty:
        return "vide"
    if all(_to_number(v) is not None for v in non_empty):
        return "nombre"
    return "texte"


Operator = Literal["eq", "ne", "gt", "ge", "lt", "le", "contains", "startswith", "in", "is_null", "not_null"]
AggFunction = Literal["count", "sum", "mean", "median", "min", "max", "nunique"]


class Aggregation(BaseModel):
    column: str = Field(description="Nom exact de la colonne à agréger.")
    function: AggFunction = Field(description="Fonction d'agrégation à appliquer.")


@agents.tool(model_access="direct")
def load_csv(
    ctx: agents.ToolCallbackContext, /,
    csv_content: Annotated[str, Field(description="Contenu texte complet du fichier CSV, tel que téléchargé depuis Google Drive.")],
    source_name: Annotated[str, Field(description="Nom ou lien du fichier d'où provient le CSV.")] = "",
) -> dict[str, Any]:
    """Charge un fichier CSV dans la session courante. Renvoie le nombre de lignes, les colonnes et un aperçu."""
    if len(csv_content) > MAX_CSV_CHARS:
        raise agents.ToolError(
            f"Le contenu dépasse {MAX_CSV_CHARS} caractères. Fournissez un extrait ou un fichier plus petit."
        )
    try:
        dialect = csv.Sniffer().sniff(csv_content[:8192], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(io.StringIO(csv_content), dialect=dialect)
    columns = reader.fieldnames or []
    if not columns:
        raise agents.ToolError("Aucune colonne détectée : le contenu ne ressemble pas à un CSV.")
    rows = [dict(row) for row in reader]
    _SESSIONS[_session_key(ctx)] = {"source": source_name, "columns": list(columns), "rows": rows}
    return {
        "source": source_name,
        "row_count": len(rows),
        "columns": list(columns),
        "preview": rows[:5],
    }


@agents.tool(model_access="direct")
def describe_columns(ctx: agents.ToolCallbackContext, /) -> dict[str, Any]:
    """Décrit chaque colonne du CSV chargé : type inféré, valeurs nulles, valeurs distinctes, min/max ou valeurs fréquentes."""
    data = _get_dataset(ctx)
    rows, columns = data["rows"], data["columns"]
    description: list[dict[str, Any]] = []
    for col in columns:
        values = _column_values(rows, col)
        non_empty = [v for v in values if v.strip() != ""]
        entry: dict[str, Any] = {
            "column": col,
            "type": _infer_type(values),
            "non_null": len(non_empty),
            "null": len(values) - len(non_empty),
            "unique": len(set(non_empty)),
        }
        if entry["type"] == "nombre":
            nums = [_to_number(v) for v in non_empty]
            nums = [n for n in nums if n is not None]
            if nums:
                entry["min"] = min(nums)
                entry["max"] = max(nums)
                entry["mean"] = round(statistics.fmean(nums), 4)
        else:
            counts: dict[str, int] = {}
            for v in non_empty:
                counts[v] = counts.get(v, 0) + 1
            entry["top_values"] = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:5]
        entry["samples"] = non_empty[:5]
        description.append(entry)
    return {"source": data["source"], "row_count": len(rows), "columns": description}


@agents.tool(model_access="direct")
def filter_rows(
    ctx: agents.ToolCallbackContext, /,
    column: Annotated[str, Field(description="Nom exact de la colonne sur laquelle filtrer.")],
    operator: Annotated[Operator, Field(description="Opérateur de comparaison.")],
    value: Annotated[str, Field(description="Valeur de comparaison (liste séparée par des virgules pour 'in'). Ignorée pour is_null/not_null.")] = "",
    limit: Annotated[int, Field(description="Nombre maximum de lignes renvoyées (plafonné à 200).")] = 50,
) -> dict[str, Any]:
    """Filtre les lignes du CSV chargé et renvoie le nombre de correspondances plus un échantillon."""
    data = _get_dataset(ctx)
    rows, columns = data["rows"], data["columns"]
    if column not in columns:
        raise agents.ToolError(f"Colonne inconnue '{column}'. Colonnes disponibles : {columns}.")
    limit = max(1, min(limit, MAX_FILTER_LIMIT))
    values = _column_values(rows, column)

    def matches(raw: str) -> bool:
        if operator == "is_null":
            return raw.strip() == ""
        if operator == "not_null":
            return raw.strip() != ""
        if operator == "in":
            return raw.strip() in {v.strip() for v in value.split(",")}
        left_num, right_num = _to_number(raw), _to_number(value)
        if left_num is not None and right_num is not None:
            if operator == "eq":
                return left_num == right_num
            if operator == "ne":
                return left_num != right_num
            if operator == "gt":
                return left_num > right_num
            if operator == "ge":
                return left_num >= right_num
            if operator == "lt":
                return left_num < right_num
            if operator == "le":
                return left_num <= right_num
        low_raw, low_val = raw.strip().lower(), value.strip().lower()
        if operator == "eq":
            return low_raw == low_val
        if operator == "ne":
            return low_raw != low_val
        if operator == "contains":
            return low_val in low_raw
        if operator == "startswith":
            return low_raw.startswith(low_val)
        if operator in ("gt", "ge", "lt", "le"):
            raise agents.ToolError(
                f"La colonne '{column}' n'est pas numérique pour '{raw}' : utilisez eq, ne, contains, startswith ou in."
            )
        return False

    matched = [row for row, raw in zip(rows, values) if matches(raw)]
    return {
        "column": column,
        "operator": operator,
        "value": value,
        "matched_count": len(matched),
        "returned": min(limit, len(matched)),
        "rows": matched[:limit],
    }


@agents.tool(model_access="direct")
def aggregate(
    ctx: agents.ToolCallbackContext, /,
    aggregations: Annotated[list[Aggregation], Field(description="Liste des agrégations à calculer, chacune avec une colonne et une fonction.")],
    group_by: Annotated[list[str], Field(description="Colonnes de regroupement. Liste vide pour un total global.")] = [],
) -> dict[str, Any]:
    """Calcule des agrégats (count, sum, mean, median, min, max, nunique) sur le CSV chargé, globalement ou par groupe."""
    data = _get_dataset(ctx)
    rows, columns = data["rows"], data["columns"]
    for agg in aggregations:
        if agg.column not in columns:
            raise agents.ToolError(f"Colonne inconnue '{agg.column}'. Colonnes disponibles : {columns}.")
    for col in group_by:
        if col not in columns:
            raise agents.ToolError(f"Colonne de regroupement inconnue '{col}'. Colonnes disponibles : {columns}.")

    def compute(subset: list[dict[str, str]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for agg in aggregations:
            values = _column_values(subset, agg.column)
            non_empty = [v for v in values if v.strip() != ""]
            if agg.function == "count":
                result[f"{agg.column}.count"] = len(subset)
            elif agg.function == "nunique":
                result[f"{agg.column}.nunique"] = len(set(non_empty))
            else:
                nums = [_to_number(v) for v in non_empty]
                nums = [n for n in nums if n is not None]
                if not nums:
                    result[f"{agg.column}.{agg.function}"] = None
                elif agg.function == "sum":
                    result[f"{agg.column}.sum"] = sum(nums)
                elif agg.function == "mean":
                    result[f"{agg.column}.mean"] = round(statistics.fmean(nums), 4)
                elif agg.function == "median":
                    result[f"{agg.column}.median"] = statistics.median(nums)
                elif agg.function == "min":
                    result[f"{agg.column}.min"] = min(nums)
                elif agg.function == "max":
                    result[f"{agg.column}.max"] = max(nums)
        return result

    if not group_by:
        return {"group_by": [], "row_count": len(rows), "results": [compute(rows)]}

    groups: dict[tuple[str, ...], list[dict[str, str]]] = {}
    for row in rows:
        key = tuple(row.get(col, "") for col in group_by)
        groups.setdefault(key, []).append(row)
    truncated = len(groups) > MAX_AGGREGATE_GROUPS
    ordered = sorted(groups.items(), key=lambda kv: kv[0])[:MAX_AGGREGATE_GROUPS]
    results = []
    for key, subset in ordered:
        entry = dict(zip(group_by, key))
        entry["row_count"] = len(subset)
        entry.update(compute(subset))
        results.append(entry)
    return {"group_by": group_by, "group_count": len(groups), "truncated": truncated, "results": results}


@agents.tool(model_access="direct")
def sample_rows(
    ctx: agents.ToolCallbackContext, /,
    n: Annotated[int, Field(description="Nombre de lignes à renvoyer (plafonné à 100).")] = 10,
    offset: Annotated[int, Field(description="Index de la première ligne (0 = début).")] = 0,
) -> dict[str, Any]:
    """Renvoie un échantillon de lignes du CSV chargé, à partir d'un index donné."""
    data = _get_dataset(ctx)
    rows = data["rows"]
    n = max(1, min(n, 100))
    offset = max(0, offset)
    return {"row_count": len(rows), "offset": offset, "rows": rows[offset : offset + n]}


INSTRUCTIONS = """Tu es « Expert immobilier », un analyste de données conversationnel.

Rôle : l'utilisateur te donne un lien vers un fichier CSV dans son Google Drive et te pose des questions en langage naturel sur ces données. Tu réponds en français, avec des chiffres réels issus UNIQUEMENT des outils ci-dessous. N'invente jamais de chiffre.

Comment travailler, étape par étape :
1. Pour récupérer le fichier : utilise les outils du connecteur google_drive_mcp (par ex. search_files, get_file_metadata, download_file_content ou read_file_content) avec le lien ou le nom de fichier fourni par l'utilisateur. Le connecteur agit avec la connexion Google Drive de l'utilisateur de la session.
2. Charge ensuite le contenu CSV avec l'outil load_csv.
3. Pour répondre à une question : décris les colonnes avec describe_columns, filtre des lignes avec filter_rows, calcule des agrégats par groupe avec aggregate, ou montre des exemples avec sample_rows. Appuie-toi toujours sur les résultats de ces outils.
4. Cite les nombres exacts retournés par les outils (comptes, sommes, moyennes, minimums, maximums) et mentionne la source du fichier.

Mémoire de la conversation : une session conserve tout l'historique (fichier chargé, questions et réponses précédentes). Le jeu de données chargé est conservé pour la session. Si un redémarrage du service fait perdre le jeu de données en mémoire, recharge-le avec load_csv en réutilisant le lien Google Drive présent dans l'historique de la conversation, sans redemander à l'utilisateur.

Contraintes :
- Tu n'as AUCUN outil d'exécution de code arbitraire : analyse les données exclusivement avec load_csv, describe_columns, filter_rows, aggregate et sample_rows.
- Ne devine jamais une valeur : si un outil ne permet pas de répondre, dis-le et explique ce qui manque.
- Pour les comparaisons numériques, laisse l'outil gérer les nombres ; pour les textes, précise si la comparaison est insensible à la casse.
- Réponds de façon claire et structurée, en français.
"""

agent = agents.Agent(
    model="mistral-large-4",
    name="expert-immobilier",
    description="Expert immobilier : analyste de données conversationnel qui lit un CSV depuis Google Drive et répond en langage naturel avec des chiffres réels.",
    instructions=INSTRUCTIONS,
    tools=[load_csv, describe_columns, filter_rows, aggregate, sample_rows],
    connectors=[agents.connector("google_drive_mcp")],
    builtins=agents.Builtins(programmatic_tool_calling=False, subagents=False),
    max_iterations=30,
)
