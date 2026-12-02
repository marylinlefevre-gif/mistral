# Expert immobilier (expert-immobilier)

Agent analyste de données conversationnel construit avec le SDK Agent de Mistral
(`mistralai-agents`). Il lit un fichier CSV depuis le Google Drive de l'utilisateur
via le connecteur `google_drive_mcp`, puis répond en langage naturel à l'aide d'outils
fixes : `load_csv`, `describe_columns`, `filter_rows`, `aggregate`, `sample_rows`.
L'agent n'a pas de sandbox : aucune exécution de code arbitraire sur l'hôte,
et les données ne sont manipulées que par ces outils fixes
(appelés directement, en `model_access="direct"`).

## Déploiement (Mistral Cloud, déploiement géré)

Le projet est déployé depuis ce dépôt GitHub :

- dépôt : `marylinlefevre-gif/mistral`, répertoire `agents/expert-immobilier`
- déploiement géré « hardened » (l'agent agit au nom de l'utilisateur de la session
  pour lire son Google Drive).

## Interaction

- Dans Vibe (chat.mistral.ai) : ouvrir l'agent « Managed Agents » nommé `expert-immobilier`, puis lui donner le lien du CSV et poser des questions ; la session conserve le fichier et la conversation.
- En CLI : `mistral agents chat expert-immobilier`
- Par API : `agents.Agent.load_from(agent_name="expert-immobilier")` puis `start_session()` pour une conversation à plusieurs messages.
