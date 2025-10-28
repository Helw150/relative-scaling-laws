import marimo

app = marimo.App(app_title="Smoke Test")


@app.cell
def _():
    x = 42
    return (x,)


@app.cell
def _(x):
    import marimo as mo
    mo.md(f"Smoke x = {x}")
    return


if __name__ == "__main__":
    app.run()

