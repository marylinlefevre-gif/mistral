# Rédacteur réseaux sociaux — agent analyste de données CSV

Agent conversationnel construit avec le SDK Agent de Mistral (`mistralai-agents`, `from mistralai import agents`), déployé en déploiement géré sur Mistral Cloud.

L'utilisateur donne un lien vers un fichier CSV dans son Google Drive et pose des questions en langage naturel. L'agent utilise le connecteur `google_drive_mcp` (connexion Google Drive de l'utilisateur qui lance la session) pour télécharger le fichier, puis quatre outils fixes, sans exécution de code arbitraire :

- `load_csv` : charge le CSV dans la session (contenu base64 retourné par `download_file_content`) ;
- `describe_columns` : décrit chaque colonne (type, nulls, cardinalité, stats) ;
- `filter_rows` : filtre les lignes selon une condition ;
- `group_aggregate` : agrégats (count, sum, mean, median, min, max, nunique) par groupe.

Les sessions sont persistées côté Mistral : l'agent se souviens du fichier et de la conversation pour les questions de suivi. Quand un contenu réseaux sociaux est demandé, la réponse est un JSON structuré avec les clés `texte_facebook`, `légende_instagram`, `hastag`, `prompt_visuel`.

## Déploiement

Le déploiement géré est créé depuis ce dépôt GitHub (branche poussée, répertoire `agents/redacteur-reseaux-sociaux/`) via `deploy_workflow_deployment` avec `hardened=true` (l'agent agit au nom de l'utilisateur de la session via son connecteur Google Drive).

## Interaction

- Dans Vibe / Vibe Code Web : le lien `https://chat.mistral.ai/managed-agents/redacteur-reseaux-sociaux` (fourni à la fin du déploiement) ;
- en CLI : `mistral agents chat redacteur-reseaux-sociaux` ;
- par code : `agents.Agent.load_from(agent_name="redacteur-reseaux-sociaux")` puis `start_session()` / `session.run(...)`.
