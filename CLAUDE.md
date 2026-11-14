# bach-propagation — instrucciones para agentes

El sistema de la tesis: backend (FastAPI + PyTorch + music21) y frontend
(Next.js + Tailwind v4 + shadcn/ui) en un solo repo, a propósito.

Repos hermanos en `~/aura-lab/`:
- `bach-propagation-thesis` — el documento LaTeX
- `bach-propagation-kb` — el razonamiento, con las convenciones canónicas

---

## 1. Git: commitea y pushea, NUNCA fusiones

**Sí:** `git add`, `git commit`, `git push origin <rama-actual>`, `gh pr create`.

**No, jamás:** `git merge`, `gh pr merge`, `git push --force`, push directo a
`main` o `develop`, crear ramas sin que te lo pidan.

**Al iniciar sesión: trabaja directamente en la rama actual. No crees una rama
nueva.** Ramas: `main` ← `develop` ← `feature/*`, `fix/*`, `hotfix/*`.

Política completa en `bach-propagation-kb/90-meta/git-policy.md`.

---

## 2. Idioma

**Código en inglés, prosa en español.** Identificadores, comentarios, docstrings,
mensajes que el programa imprime y nombres de steps de CI: **inglés, sin
excepciones**. README y markdown de contexto (este archivo incluido): **español**.

La prueba: ¿lo abriría un intérprete o un runner de CI? Inglés. ¿Es prosa que lee
Aura? Español.

```bash
cd backend && python scripts/check_language.py
```

Detalle en `bach-propagation-kb/90-meta/code-conventions.md`.

---

## 3. Entorno

**uv, nunca pip.** Python fijado en 3.12 (`backend/.python-version`).

```bash
cd backend
uv sync --group dev
uv run pytest -q
```

`uv.lock` se versiona. Si cambias dependencias, re-lockea y commitea el lock.

---

## 4. Estilo

- Docstrings estilo Google con `Args:` y `Returns:`; type hints obligatorios
- `Fraction` para cálculos temporales, nunca `float`
- Nada de `except:` desnudo — traga `KeyboardInterrupt`. Usa `except Exception:`
- Todo módulo lleva tests en `tests/`, espejando la estructura de `src/`
- music21 para todo el procesamiento musical

---

## 5. Antes de dar algo por terminado

```bash
cd backend
uv run pytest -q                    # 940 pasando, 17 skipped
python scripts/check_language.py
```

Si tocas un módulo que tiene nota en el KB, di en la PR qué IDs quedan
desfasados. No edites el KB desde aquí.
