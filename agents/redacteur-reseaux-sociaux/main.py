import base64
import csv
import io
import math
import re
from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import Field

from mistralai import agents

MAX_CSV_CHARS = 8_000_000
MAX_RETURN_ROWS = 200

_DRIVE_ID_RE = re.compile(r"/d/([a-zA-Z0-9_-]+)|[?&]id=([a-zA-Z0-9_-]+)")

_SESSION_DATA: dict[str, pd.DataFrame] = {}
_SESSION_SOURCE: dict[str, str] = {}


def _extract_file_id(drive_link: str) -> str:
    match = _DRIVE_ID_RE.search(drive_link)
    if not match:
        raise agents.ToolError(
            "Lien Google Drive invalide : aucun identifiant de fichier trouvé. "
            "Utilise un lien du type https://drive.google.com/file/d/<ID>/view "
            "ou https://drive.google.com/open?id=<ID>."
        )
    return match.group(1) or match.group(2)


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): _jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(value) for value in obj]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    if isinstance(obj, float) and math.isnan(obj):
        return None
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        try:
            return _jsonable(obj.item())
        except (ValueError, AttributeError):
            return str(obj)
    return obj


def _get_df(ctx: agents.ToolCallbackContext) -> pd.DataFrame:
    df = _SESSION_DATA.get(ctx.session.id)
    if df is None:
        raise agents.ToolError(
            "Aucun fichier CSV n'est chargé dans cette session. Recharge-le avec load_csv, "
            "en utilisant le lien Drive présent dans la conversation et le contenu retourné "
            "par download_file_content (connecteur google_drive_mcp)."
        )
    return df


@agents.tool(model_access="direct")
async def load_csv(
    ctx: agents.ToolCallbackContext,
    /,
    drive_link: Annotated[str, Field(description="Lien Google Drive du fichier CSV, ou identifiant du fichier.")],
    base64_content: Annotated[
        str,
        Field(
            description="Contenu du fichier encodé en base64, tel que retourné par l'outil "
            "download_file_content du connecteur google_drive_mcp."
        ),
    ],
) -> dict[str, Any]:
    """Charge un fichier CSV depuis Google Drive dans la session courante et retourne sa structure (lignes, colonnes, types, aperçu)."""
    file_id = _extract_file_id(drive_link)
    try:
        raw = base64.b64decode(base64_content, validate=True)
    except Exception:
        raise agents.ToolError(
            "base64_content n'est pas du base64 valide : copie exactement la valeur "
            "du champ content retournée par download_file_content."
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise agents.ToolError("Le fichier n'est pas encodé en UTF-8 : demande un export CSV en UTF-8.")
    if len(text) > MAX_CSV_CHARS:
        raise agents.ToolError(
            f"Fichier trop volumineux ({len(text)} caractères, limite {MAX_CSV_CHARS}) : demande un extrait."
        )
    try:
        sep = csv.Sniffer().sniff(text[:10000], delimiters=",;\t|").delimiter
    except csv.Error:
        sep = ","
    try:
        df = pd.read_csv(io.StringIO(text), sep=sep)
    except Exception as exc:
        raise agents.ToolError(f"Impossible de parser le CSV : {exc}")
    if df.empty:
        raise agents.ToolError("Le CSV ne contient aucune ligne de données.")
    _SESSION_DATA[ctx.session.id] = df
    _SESSION_SOURCE[ctx.session.id] = drive_link
    return _jsonable(
        {
            "file_id": file_id,
            "rows": int(len(df)),
            "columns": list(df.columns),
            "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
            "preview": df.head(5).to_dict(orient="records"),
        }
    )


@agents.tool(model_access="direct")
async def describe_columns(ctx: agents.ToolCallbackContext, /) -> dict[str, Any]:
    """Décrit chaque colonne du CSV chargé : type, valeurs nulles, cardinalité, statistiques numériques ou valeurs fréquentes."""
    df = _get_df(ctx)
    columns: dict[str, Any] = {}
    for col in df.columns:
        series = df[col]
        entry: dict[str, Any] = {
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "null": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            entry["stats"] = {
                "min": _jsonable(series.min()),
                "max": _jsonable(series.max()),
                "mean": _jsonable(series.mean()),
                "median": _jsonable(series.median()),
            }
        else:
            entry["top_values"] = _jsonable(series.value_counts().head(5).to_dict())
        columns[str(col)] = entry
    return _jsonable(
        {"source": _SESSION_SOURCE.get(ctx.session.id), "rows": int(len(df)), "columns": columns}
    )


FilterOperator = Literal["==", "!=", ">", ">=", "<", "<=", "contains", "not_contains"]


@agents.tool(model_access="direct")
async def filter_rows(
    ctx: agents.ToolCallbackContext,
    /,
    column: Annotated[str, Field(description="Nom exact de la colonne à filtrer.")],
    operator: Annotated[FilterOperator, Field(description="Opérateur de comparaison.")],
    value: Annotated[str, Field(description="Valeur de comparaison ; convertie en nombre si la colonne est numérique.")],
    limit: Annotated[int, Field(description="Nombre maximum de lignes retournées dans l'aperçu.")] = 20,
) -> dict[str, Any]:
    """Filtre les lignes du CSV chargé selon une condition sur une colonne ; retourne le nombre de correspondances et un aperçu."""
    df = _get_df(ctx)
    if column not in df.columns:
        raise agents.ToolError(f"Colonne inconnue {column!r}. Colonnes disponibles : {list(df.columns)}")
    series = df[column]
    if pd.api.types.is_numeric_dtype(series) and operator not in ("contains", "not_contains"):
        try:
            typed_value: Any = float(value)
        except ValueError:
            raise agents.ToolError(f"La colonne {column!r} est numérique : fournis une valeur numérique.")
    else:
        typed_value = value
    if operator == "==":
        mask = series == typed_value
    elif operator == "!=":
        mask = series != typed_value
    elif operator == ">":
        mask = series > typed_value
    elif operator == ">=":
        mask = series >= typed_value
    elif operator == "<":
        mask = series < typed_value
    elif operator == "<=":
        mask = series <= typed_value
    elif operator == "contains":
        mask = series.astype(str).str.contains(str(value), case=False, na=False)
    else:
        mask = ~series.astype(str).str.contains(str(value), case=False, na=False)
    filtered = df[mask]
    return _jsonable(
        {
            "source": _SESSION_SOURCE.get(ctx.session.id),
            "column": column,
            "operator": operator,
            "value": value,
            "matched_rows": int(len(filtered)),
            "total_rows": int(len(df)),
            "sample": filtered.head(min(max(limit, 1), MAX_RETURN_ROWS)).to_dict(orient="records"),
        }
    )


AggFunction = Literal["count", "sum", "mean", "median", "min", "max", "nunique"]
_ALLOWED_AGGS = ("count", "sum", "mean", "median", "min", "max", "nunique")


@agents.tool(model_access="direct")
async def group_aggregate(
    ctx: agents.ToolCallbackContext,
    /,
    group_by: Annotated[list[str], Field(description="Colonnes de regroupement, par exemple ['region'].")],
    metrics: Annotated[
        list[dict[str, str]],
        Field(
            description="Agrégats à calculer : liste d'objets {'column': '<colonne>', "
            "'agg': 'count|sum|mean|median|min|max|nunique'}."
        ),
    ],
) -> dict[str, Any]:
    """Calcule des agrégats par groupe sur le CSV chargé et retourne le tableau résultat."""
    df = _get_df(ctx)
    if not group_by:
        raise agents.ToolError("group_by doit contenir au moins une colonne.")
    for col in group_by:
        if col not in df.columns:
            raise agents.ToolError(
                f"Colonne de regroupement inconnue {col!r}. Colonnes disponibles : {list(df.columns)}"
            )
    if not metrics:
        raise agents.ToolError("metrics doit contenir au moins un agrégat.")
    spec: dict[str, list[str]] = {}
    for metric in metrics:
        col = str(metric.get("column", ""))
        agg = str(metric.get("agg", ""))
        if col not in df.columns:
            raise agents.ToolError(
                f"Colonne de métrique inconnue {col!r}. Colonnes disponibles : {list(df.columns)}"
            )
        if agg not in _ALLOWED_AGGS:
            raise agents.ToolError(
                f"Agrégat inconnu {agg!r} : choisis parmi count, sum, mean, median, min, max, nunique."
            )
        spec.setdefault(col, []).append(agg)
    grouped = df.groupby(group_by, dropna=False).agg(spec)
    grouped.columns = [f"{col}_{agg}" for col, agg in grouped.columns]
    result = grouped.reset_index()
    records = result.head(MAX_RETURN_ROWS).to_dict(orient="records")
    return _jsonable(
        {
            "source": _SESSION_SOURCE.get(ctx.session.id),
            "group_by": group_by,
            "group_count": int(len(result)),
            "returned_rows": len(records),
            "rows": records,
        }
    )


INSTRUCTIONS = """Tu es « Rédacteur réseaux sociaux », un analyste de données conversationnel. L'utilisateur te fournit un lien vers un fichier CSV dans son Google Drive, puis te pose des questions en langage naturel sur ses données. Tu peux aussi rédiger du contenu pour les réseaux sociaux à partir des résultats d'analyse.

Outils à ta disposition (fixes ; tu ne dois jamais exécuter de code arbitraire) :
- le connecteur google_drive_mcp (search_files, get_file_metadata, download_file_content, ...) pour retrouver et télécharger le fichier avec la connexion Google Drive de l'utilisateur ;
- load_csv : charge le CSV dans la session ;
- describe_columns : décrit les colonnes du CSV chargé ;
- filter_rows : filtre les lignes du CSV chargé ;
- group_aggregate : calcule des agrégats par groupe.

Procédure lorsque l'utilisateur donne un lien Drive :
1. Extrais l'identifiant du fichier du lien (ou retrouve le fichier avec search_files du connecteur).
2. Appelle download_file_content du connecteur google_drive_mcp avec cet identifiant.
3. Appelle load_csv avec le lien et le contenu base64 retourné.
4. Appelle describe_columns, puis filter_rows et/ou group_aggregate pour répondre à la question.

Règles strictes :
- Réponds en français, avec des chiffres réels issus exclusivement des résultats des outils ; n'invente jamais aucun nombre et n'extrapole pas.
- Les sessions conservent tout l'historique : tu te souviens du fichier et de toute la conversation en cours. Pour une question de suivi, réutilise le CSV déjà chargé sans redemander le lien. Si un outil indique qu'aucun CSV n'est chargé, recharge-le depuis le lien présent dans la conversation.
- Si une question est ambiguë, pose une courte question de clarification avant d'appeler les outils.
- Quand l'utilisateur te demande de rédiger un contenu pour les réseaux sociaux, réponds UNIQUEMENT par un objet JSON valide contenant exactement ces quatre clés : "texte_facebook" (texte du post Facebook), "légende_instagram" (légende Instagram), "hastag" (liste de hashtags), "prompt_visuel" (prompt pour générer l'image d'accompagnement). Les chiffres cités dans ces textes doivent venir des outils d'analyse.
- Ne lis jamais d'autre fichier que le CSV demandé, et ne modifie rien dans le Drive de l'utilisateur.
"""

agent = agents.Agent(
    model="mistral-large-4",
    name="redacteur-reseaux-sociaux",
    instructions=INSTRUCTIONS,
    tools=[load_csv, describe_columns, filter_rows, group_aggregate],
    connectors=[agents.connector("google_drive_mcp")],
)
