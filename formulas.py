import altair as alt
import matplotlib.pyplot as plt
import polars as pl
import polars.selectors as cs
import seaborn as sns


def origen_stock(data: pl.DataFrame) -> pl.DataFrame:
    """FORMULA PARA CATALOGAR QUÉ USO TIENE CADA STOCKCODE.

    Algunos de los stockcode no pertenecen a productos reales, sino a ajustes o envios.
    """
    sc = pl.col("StockCode").str.strip_chars()
    return data.with_columns(
        tipo_stock=(
            pl.when(sc.str.contains(r"^\d{5}$"))
            .then(pl.lit("Producto estándar"))  # Mayoria de productos
            .when(sc.str.contains(r"^\d{5}[a-zA-Z]+$"))
            .then(pl.lit("Variante"))  # Tallas, colores...
            .when(sc.str.starts_with("gift_"))
            .then(pl.lit("Tarjeta regalo"))
            .when(sc.is_in(["POST", "DOT", "C2"]))
            .then(pl.lit("Envío"))  # Códigos extra
            .when(
                sc.is_in(
                    [
                        "D",
                        "M",
                        "S",
                        "BANK CHARGES",
                        "AMAZONFEE",
                        "CRUK",
                        "ADJUST",
                        "ADJUST2",
                        "B",
                        "m",
                    ]
                )
            )
            .then(pl.lit("Ajuste"))  # Comisiones, manual y ajustes
            .otherwise(
                pl.lit("Otro")
            )  # Articulos PADS (relleno con precio 0,01), y descatalogados sin cliente. Se suprimiran
        )
    )


def agrupar(df: pl.DataFrame) -> pl.DataFrame:
    """Agrupa las transacciones por CustomerID con métricas agregadas."""
    data_group = df.group_by(["CustomerID"]).agg(
        pl.n_unique("InvoiceNo").alias("Distinct Invoices"),
        pl.n_unique("StockCode").alias("Distinct Stock"),
        pl.sum("Quantity"),
        pl.count("CustomerID").alias("Count"),
        pl.sum("Importe"),
        pl.mean("Cancelled").alias("Cancelled%"),
        pl.mean("UnitPrice"),
    )
    return data_group


def histo(
    df: pl.DataFrame, n_cols: int = 3, excluir: list[str] | None = None
) -> alt.ConcatChart:
    """Genera histogramas en cuadrícula para las columnas numéricas del DataFrame."""
    selector = cs.numeric()

    if excluir:
        selector = selector.exclude(excluir)

    cols_num = df.select(selector).columns

    graficos = [
        df.select(col)
        .plot.bar(x=alt.X(col, bin=alt.Bin(maxbins=30)), y="count()")
        .properties(width=250, height=180, title=col)
        for col in cols_num
    ]

    return alt.concat(*graficos, columns=n_cols)


def matriz_corr(df: pl.DataFrame):
    """FORMULA PARA SACAR RAPIDAMENTE UNA MATRIZ DE CORRELACION."""
    corr_df = df.select(cs.numeric()).corr()

    cols = corr_df.columns

    plt.figure(figsize=(8, 6))
    sns.heatmap(
        corr_df,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        xticklabels=cols,
        yticklabels=cols,
    )
    return plt.show()


def metodo_IQR(df: pl.DataFrame, columnas: list[str] | None = None) -> dict:
    """Calcula el número de outliers detectados por columna según el método IQR."""
    # Si no se especifican columnas, selecciona automáticamente todas las numéricas
    if columnas is None:
        columnas = df.select(cs.numeric()).columns

    cols = pl.col(columnas)
    q1 = cols.quantile(0.25, interpolation="linear")
    q3 = cols.quantile(0.75, interpolation="linear")
    iqr = q3 - q1

    lim_inf = q1 - 1.5 * iqr
    lim_sup = q3 + 1.5 * iqr

    # Devuelve un diccionario con el total de outliers detectados por cada columna
    return df.select(((cols < lim_inf) | (cols > lim_sup)).sum()).to_dicts()[0]


def include_conteo_outliers(
    df: pl.DataFrame,
    col_particion: str = "StockCode",
    columnas: list[str] | None = None,
    col_conteo: str = "n_outliers",
    col_origen: str = "columnas_outlier",
) -> pl.DataFrame:
    """Añade columnas con el conteo y origen de outliers por grupo usando IQR."""
    if columnas is None:
        columnas = df.select(cs.numeric() - cs.by_name(col_particion)).columns

    def condicion_outlier(col_name: str) -> pl.Expr:
        c = pl.col(col_name)
        q1 = c.quantile(0.25, interpolation="linear").over(col_particion)
        q3 = c.quantile(0.75, interpolation="linear").over(col_particion)
        iqr = q3 - q1
        return ((c < q1 - 1.5 * iqr) | (c > q3 + 1.5 * iqr)).fill_null(False)

    condiciones = [condicion_outlier(c) for c in columnas]
    nombres_condicionales = [
        pl.when(cond).then(pl.lit(c)) for c, cond in zip(columnas, condiciones)
    ]

    return df.with_columns(
        [
            pl.sum_horizontal(condiciones).alias(col_conteo),
            pl.concat_str(
                nombres_condicionales, separator=", ", ignore_nulls=True
            )
            .replace("", None)
            .alias(col_origen),
        ]
    )
