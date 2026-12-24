import os
import zipfile
import json
from datetime import datetime, timezone
import requests
import numpy as np
import pandas as pd
import xarray as xr
import rioxarray
import cdsapi
import geopandas as gpd
from shapely.ops import unary_union
from rasterstats import zonal_stats
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

# ==========================================
# 1. CENTRALES CON LOS MISMOS IDs DEL VISOR 3D
# ==========================================
centrales_data = [
    {"id": "ITAIPU",            "nombre": "Itaipú",            "pais": "Brasil / Paraguay",    "cuenca": "Río Paraná",        "capacidad_mw": 14000, "nivel_embalse": 92, "lon": -54.588, "lat": -25.408, "fuente_default": "ONS Brasil / Itaipú Binacional"},
    {"id": "BELO_MONTE",        "nombre": "Belo Monte",        "pais": "Brasil",               "cuenca": "Río Xingu",         "capacidad_mw": 11233, "nivel_embalse": 74, "lon": -51.777, "lat": -3.123,  "fuente_default": "ONS Brasil (Oficial)"},
    {"id": "GURI",              "nombre": "Guri",              "pais": "Venezuela",            "cuenca": "Río Caroní",        "capacidad_mw": 10235, "nivel_embalse": 84, "lon": -62.998, "lat": 7.766,   "fuente_default": "CORPOELEC / Edelca (Ref. Operativa)"},
    {"id": "TUCURUI",           "nombre": "Tucuruí",           "pais": "Brasil",               "cuenca": "Río Tocantins",     "capacidad_mw": 8370,  "nivel_embalse": 79, "lon": -49.648, "lat": -3.831,  "fuente_default": "ONS Brasil (Oficial)"},
    {"id": "PAULO_AFONSO",      "nombre": "Paulo Afonso",      "pais": "Brasil",               "cuenca": "Río São Francisco", "capacidad_mw": 4279,  "nivel_embalse": 58, "lon": -38.214, "lat": -9.397,  "fuente_default": "ONS Brasil (Oficial)"},
    {"id": "JIRAU",             "nombre": "Jirau",             "pais": "Brasil",               "cuenca": "Río Madeira",       "capacidad_mw": 3750,  "nivel_embalse": 71, "lon": -64.643, "lat": -9.266,  "fuente_default": "ONS Brasil (Oficial)"},
    {"id": "SANTO_ANTONIO",     "nombre": "Santo Antônio",     "pais": "Brasil",               "cuenca": "Río Madeira",       "capacidad_mw": 3568,  "nivel_embalse": 72, "lon": -63.951, "lat": -8.802,  "fuente_default": "ONS Brasil (Oficial)"},
    {"id": "ILHA_SOLTEIRA",     "nombre": "Ilha Solteira",     "pais": "Brasil",               "cuenca": "Río Paraná",        "capacidad_mw": 3444,  "nivel_embalse": 77, "lon": -51.365, "lat": -20.382, "fuente_default": "ONS Brasil (Oficial)"},
    {"id": "YACYRETA",          "nombre": "Yacyretá",          "pais": "Argentina / Paraguay", "cuenca": "Río Paraná",        "capacidad_mw": 3200,  "nivel_embalse": 91, "lon": -56.737, "lat": -27.482, "fuente_default": "EBY / Reporte Hidrológico Yacyretá"},
    {"id": "MACAGUA",           "nombre": "Macagua",           "pais": "Venezuela",            "cuenca": "Río Caroní",        "capacidad_mw": 3167,  "nivel_embalse": 85, "lon": -62.668, "lat": 8.304,   "fuente_default": "CORPOELEC / Edelca (Ref. Operativa)"},
    {"id": "XINGO",             "nombre": "Xingó",             "pais": "Brasil",               "cuenca": "Río São Francisco", "capacidad_mw": 3162,  "nivel_embalse": 61, "lon": -37.965, "lat": -9.625,  "fuente_default": "ONS Brasil (Oficial)"},
    {"id": "HIDROITUANGO",      "nombre": "Hidroituango",      "pais": "Colombia",             "cuenca": "Río Cauca",         "capacidad_mw": 2400,  "nivel_embalse": 82, "lon": -75.664, "lat": 7.135,   "fuente_default": "XM / reservoirs.earth (Antioquia)"},
    {"id": "CARUACHI",          "nombre": "Caruachi",          "pais": "Venezuela",            "cuenca": "Río Caroní",        "capacidad_mw": 2160,  "nivel_embalse": 83, "lon": -62.798, "lat": 8.157,   "fuente_default": "CORPOELEC / Edelca (Ref. Operativa)"},
    {"id": "SALTO_GRANDE",      "nombre": "Salto Grande",      "pais": "Argentina / Uruguay",  "cuenca": "Río Uruguay",       "capacidad_mw": 1890,  "nivel_embalse": 76, "lon": -57.938, "lat": -31.275, "fuente_default": "CTM Salto Grande / Parte Diario"},
    {"id": "PIEDRA_DEL_AGUILA", "nombre": "Piedra del Águila", "pais": "Argentina",            "cuenca": "Río Limay",         "capacidad_mw": 1400,  "nivel_embalse": 64, "lon": -70.013, "lat": -40.078, "fuente_default": "CAMMESA / ORSEP Comahue"},
    {"id": "GUAVIO",            "nombre": "Del Guavio",        "pais": "Colombia",             "cuenca": "Río Guavio",        "capacidad_mw": 1213,  "nivel_embalse": 69, "lon": -73.508, "lat": 4.723,   "fuente_default": "XM / reservoirs.earth (Cundinamarca)"},
    {"id": "EL_CHOCON",         "nombre": "El Chocón",         "pais": "Argentina",            "cuenca": "Río Limay",         "capacidad_mw": 1200,  "nivel_embalse": 23, "lon": -68.751, "lat": -39.273, "fuente_default": "CAMMESA / ORSEP Comahue"},
    {"id": "MANTARO",           "nombre": "Mantaro",           "pais": "Perú",                 "cuenca": "Río Mantaro",       "capacidad_mw": 1008,  "nivel_embalse": 53, "lon": -74.654, "lat": -12.213, "fuente_default": "COES SINAC Perú (Ref. Operativa)"},
    {"id": "RALCO",             "nombre": "Ralco",             "pais": "Chile",                "cuenca": "Río Biobío",        "capacidad_mw": 690,   "nivel_embalse": 21, "lon": -71.552, "lat": -37.998, "fuente_default": "Coordinador Eléctrico / reservoirs.earth"},
    {"id": "PENOL_GUATAPE",     "nombre": "Guatapé",           "pais": "Colombia",             "cuenca": "Río Nare",          "capacidad_mw": 560,   "nivel_embalse": 67, "lon": -75.161, "lat": 6.232,   "fuente_default": "XM / reservoirs.earth (Antioquia)"}
]

# ==========================================
# 1B. ACTUALIZACIÓN AUTOMÁTICA DE NIVELES DE EMBALSE
# ==========================================
def actualizar_niveles_oficiales(centrales):
    ahora_utc = datetime.now(timezone.utc)
    anio_actual = ahora_utc.year
    fecha_hoy_str = ahora_utc.strftime("%Y-%m-%d")

    niveles_previos = {}
    if os.path.exists("datos_sequia_seas5.json"):
        try:
            with open("datos_sequia_seas5.json", "r", encoding="utf-8") as f:
                prev_data = json.load(f)
                for k, v in prev_data.get("represas", {}).items():
                    if "nivel_embalse" in v:
                        fuente_prev = v.get("fuente_nivel", "")
                        if fuente_prev and fuente_prev != "Referencia base":
                            niveles_previos[k] = (
                                v["nivel_embalse"],
                                fuente_prev,
                                v.get("fecha_nivel", fecha_hoy_str)
                            )
        except Exception:
            pass

    for c in centrales:
        if c["id"] in niveles_previos:
            c["nivel_embalse"], c["fuente_nivel"], c["fecha_nivel"] = niveles_previos[c["id"]]
        else:
            c["fuente_nivel"] = c["fuente_default"]
            c["fecha_nivel"] = fecha_hoy_str

    # -------------------------------------------------
    # A. BRASIL -> ONS Dados Abertos (CSV oficial diario)
    # -------------------------------------------------
    try:
        print("Consultando niveles oficiales ONS (Brasil)...")
        url_ons = f"https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/ear_reservatorio_di/EAR_DIARIO_RESERVATORIO_{anio_actual}.csv"
        df_ons = pd.read_csv(url_ons, sep=";")
        df_ons.columns = [col.strip().lower() for col in df_ons.columns]

        col_nom = next((c for c in df_ons.columns if "nom_reservatorio" in c or "reservatorio" in c), None)
        col_val = next((c for c in df_ons.columns if "ear_verif_reservatorio_percentual" in c or "percentual" in c), None)
        col_fec = next((c for c in df_ons.columns if "ear_data" in c or "data" in c), None)

        if col_nom and col_val:
            df_ons = df_ons.dropna(subset=[col_val])
            if col_fec:
                df_ons = df_ons.sort_values(col_fec)

            mapa_ons = {
                "ITAIPU": ["ITAIPU"],
                "BELO_MONTE": ["BELO MONTE", "PIMENTAL"],
                "TUCURUI": ["TUCURUI"],
                "PAULO_AFONSO": ["PAULO AFONSO", "ITAPARICA", "SOBRADINHO"],
                "JIRAU": ["JIRAU"],
                "SANTO_ANTONIO": ["SANTO ANTONIO"],
                "ILHA_SOLTEIRA": ["ILHA SOLTEIRA"],
                "XINGO": ["XINGO"]
            }

            for c in centrales:
                if c["id"] in mapa_ons:
                    for patron in mapa_ons[c["id"]]:
                        sub = df_ons[df_ons[col_nom].str.upper().str.contains(patron, na=False)]
                        if not sub.empty:
                            ultimo = sub.iloc[-1]
                            val = float(str(ultimo[col_val]).replace(",", "."))
                            if 0 <= val <= 105:
                                c["nivel_embalse"] = round(min(val, 100.0), 1)
                                fecha_txt = str(ultimo[col_fec])[:10] if col_fec else fecha_hoy_str
                                c["fuente_nivel"] = "ONS Brasil (Oficial)"
                                c["fecha_nivel"] = fecha_txt
                                break
    except Exception as e:
        print(f"Aviso ONS Brasil (se mantiene respaldo): {e}")

    # -------------------------------------------------
    # B. COLOMBIA Y CHILE -> reservoirs.earth
    # -------------------------------------------------
    try:
        print("Consultando niveles satelitales reservoirs.earth (Colombia y Chile)...")
        r_co = requests.get("https://reservoirs.earth/map-layers/regions/co.json", timeout=20)
        if r_co.ok:
            reg_co = r_co.json().get("regions", {})
            mapa_co = {
                "HIDROITUANGO": ["Antioquia"],
                "PENOL_GUATAPE": ["Antioquia"],
                "GUAVIO": ["Cundinamarca"]
            }
            for c in centrales:
                if c["id"] in mapa_co:
                    for reg_key in mapa_co[c["id"]]:
                        if reg_key in reg_co and "avgFill" in reg_co[reg_key]:
                            val = float(reg_co[reg_key]["avgFill"])
                            c["nivel_embalse"] = round(float(np.clip(val, 0, 100)), 1)
                            c["fuente_nivel"] = f"reservoirs.earth ({reg_key})"
                            c["fecha_nivel"] = fecha_hoy_str
                            break
    except Exception as e:
        print(f"Aviso reservoirs.earth Colombia (se mantiene respaldo): {e}")

    try:
        r_cl = requests.get("https://reservoirs.earth/map-layers/regions/cl.json", timeout=20)
        if r_cl.ok:
            reg_cl = r_cl.json().get("regions", {})
            for reg_name, reg_info in reg_cl.items():
                if "BIO" in reg_name.upper() and "avgFill" in reg_info:
                    val = float(reg_info["avgFill"])
                    for c in centrales:
                        if c["id"] == "RALCO":
                            c["nivel_embalse"] = round(float(np.clip(val, 0, 100)), 1)
                            c["fuente_nivel"] = f"reservoirs.earth ({reg_name})"
                            c["fecha_nivel"] = fecha_hoy_str
                    break
    except Exception as e:
        print(f"Aviso reservoirs.earth Chile (se mantiene respaldo): {e}")

actualizar_niveles_oficiales(centrales_data)

represas = gpd.GeoDataFrame(
    centrales_data,
    geometry=gpd.points_from_xy([c["lon"] for c in centrales_data], [c["lat"] for c in centrales_data]),
    crs="EPSG:4326"
)

# ==========================================
# 2. CONEXIÓN A COPERNICUS CDS (ECMWF SEAS5)
# ==========================================
def preparar_sudamerica(da):
    renombres = {}
    for c in da.coords:
        cl = c.lower()
        if cl in ["latitude", "lat"]: renombres[c] = "y"
        elif cl in ["longitude", "lon"]: renombres[c] = "x"
    da = da.rename(renombres)
    if float(da.x.max()) > 180:
        da = da.assign_coords(x=(((da.x + 180) % 360) - 180)).sortby("x")
    if float(da.y[0]) < float(da.y[-1]):
        da = da.sortby("y", ascending=False)
    return da.sel(x=slice(-85, -30), y=slice(15, -60))

print("Descargando ECMWF SEAS5 desde Copernicus CDS...")
ahora_utc = datetime.now(timezone.utc)
anio_emision = ahora_utc.year
mes_emision = ahora_utc.month
fecha_emision_str = f"{anio_emision}-{mes_emision:02d}-01"

hc_file = "climatologia_ref_seas5.nc"
cds_disponible = False

try:
    c_cds = cdsapi.Client(
        retry_max=3,
        sleep_max=15,
        timeout=60,
    )

    # 1. Pronóstico actual (6 meses hacia adelante desde el mes en curso)
    c_cds.retrieve(
        "seasonal-monthly-single-levels",
        {
            "originating_centre": "ecmwf",
            "system": "51",
            "variable": "total_precipitation",
            "product_type": "monthly_mean",
            "year": [f"{anio_emision}"],
            "month": [f"{mes_emision:02d}"],
            "leadtime_month": ["1", "2", "3", "4", "5", "6"],
            "area": [15, -85, -60, -30],
            "data_format": "netcdf",
        },
        "seas5_forecast.nc",
    )

    # Archivo de caché local para no volver a pedir la climatología todos los meses
    if not os.path.exists(hc_file):
        print(
            "Descargando climatología de referencia (solo la primera vez, 3"
            " años)..."
        )
        c_cds.retrieve(
            "seasonal-monthly-single-levels",
            {
                "originating_centre": "ecmwf",
                "system": "51",
                "variable": "total_precipitation",
                "product_type": "monthly_mean",
                "year": [
                    "2023",
                    "2024",
                    "2025",
                ],  # Mucho más liviano que 1993-2016
                "month": [
                    f"{mes_emision:02d}"
                ],  # O el mismo mes que uses en el forecast (ej: "12")
                "leadtime_month": ["1", "2", "3", "4", "5", "6"],
                "area": [15, -85, -60, -30],
                "data_format": "netcdf",
            },
            hc_file,
        )
    else:
        print(
            f"Usando climatología en caché ({hc_file}). Se omite descarga histórica."
        )

    cds_disponible = True
except Exception as e:
    print(f"Aviso: Copernicus CDS no disponible ({e}). Se mantienen los últimos datos SEAS5.")

if cds_disponible and os.path.exists("seas5_forecast.nc") and os.path.exists(hc_file):
    ds_fc = xr.open_dataset("seas5_forecast.nc")
    ds_hc = xr.open_dataset(hc_file)

    var_fc = "tprate" if "tprate" in ds_fc.data_vars else list(ds_fc.data_vars)[0]
    var_hc = "tprate" if "tprate" in ds_hc.data_vars else list(ds_hc.data_vars)[0]

    da_fc = preparar_sudamerica(ds_fc[var_fc])
    da_hc = preparar_sudamerica(ds_hc[var_hc])

    fc_6m = da_fc.mean(dim=[d for d in da_fc.dims if d not in ["x", "y"]], skipna=True).compute()
    hc_6m = da_hc.mean(dim=[d for d in da_hc.dims if d not in ["x", "y"]], skipna=True).compute()
    hc_6m = hc_6m.interp_like(fc_6m, method="nearest")

    # Normalizar unidades (si viene en m/s ~ 1e-8, convertir a mm/día multiplicando por 86400 * 1000)
    med_hc = float(np.nanmedian(hc_6m.values))
    if med_hc < 1e-4:
        fc_mm_dia = fc_6m * 86400000.0
        hc_mm_dia = hc_6m * 86400000.0
    else:
        fc_mm_dia = fc_6m
        hc_mm_dia = hc_6m

    # Evitar explosión porcentual en zonas áridas (< 0.8 mm/día base) amortiguando el denominador
    denominador_estable = np.maximum(hc_mm_dia, 1.2)
    anomalia_pct = ((fc_mm_dia - hc_mm_dia) / denominador_estable) * 100.0
    anomalia_pct = anomalia_pct.clip(-50.0, 50.0).rio.write_crs("EPSG:4326")
    anomalia_pct.rio.to_raster("anomalia_seas5_6m_sa.tif")

    # Procesar cuencas HydroBASINS
    print("Procesando cuencas HydroBASINS...")
    shp_cuencas = "hybas_sa_lev06_v1c.shp"
    if not os.path.exists(shp_cuencas):
        with zipfile.ZipFile("hybas_sa_lev06_v1c.zip", "r") as z:
            z.extractall(".")

    cuencas = gpd.read_file(shp_cuencas).to_crs("EPSG:4326")
    aguas_arriba_map = {}
    for _, row in cuencas[["HYBAS_ID", "NEXT_DOWN"]].iterrows():
        aguas_arriba_map.setdefault(row["NEXT_DOWN"], []).append(row["HYBAS_ID"])

    def obtener_subcuencas(hybas_id):
        visitadas, pila = set(), [hybas_id]
        while pila:
            act = pila.pop()
            if act not in visitadas:
                visitadas.add(act)
                pila.extend(aguas_arriba_map.get(act, []))
        return list(visitadas)

    represas_cuenca = gpd.sjoin_nearest(
        represas.to_crs("EPSG:3857"),
        cuencas[["HYBAS_ID", "geometry"]].to_crs("EPSG:3857"),
        how="left"
    ).to_crs("EPSG:4326")

    poligonos, num_sub = [], []
    for _, row in represas_cuenca.iterrows():
        ids = obtener_subcuencas(row["HYBAS_ID"])
        num_sub.append(len(ids))
        poligonos.append(unary_union(cuencas[cuencas["HYBAS_ID"].isin(ids)].geometry))

    gdf_captacion = gpd.GeoDataFrame(geometry=poligonos, crs="EPSG:4326")

    # ==========================================
    # 4. EXPORTAR PNG (BANDA DISCRETA ESTILO NOAA), JSON Y GEOJSON
    # ==========================================
    da_r = rioxarray.open_rasterio("anomalia_seas5_6m_sa.tif").squeeze()
    min_lon, min_lat, max_lon, max_lat = da_r.rio.bounds()

    # Muestrear DIRECTAMENTE desde da_r (la misma matriz que pinta el PNG)
    LIMITE = 30.0
    resultados_represas = {}
    for idx, row in represas.iterrows():
        val_px = float(da_r.sel(x=row["lon"], y=row["lat"], method="nearest").values)
        anom = round(val_px, 1) if not np.isnan(val_px) else 0.0
        r_clima = round(float(np.clip(((LIMITE - anom) / (2.0 * LIMITE)) * 100.0, 0, 100)), 1)
        vuln_embalse = 100.0 - float(row["nivel_embalse"])
        r_oper = round((0.65 * r_clima) + (0.35 * vuln_embalse), 1)
        dam_id = row["id"]

        # Log de diagnóstico en Actions para verificar que coincide con el mapa
        if dam_id in ["BELO_MONTE", "TUCURUI", "ITAIPU", "YACYRETA"]:
            print(f"[DEBUG] {dam_id}: lon={row['lon']}, lat={row['lat']} -> anomalia_pct={anom}%")

        resultados_represas[dam_id] = {
            "nivel_embalse": float(row["nivel_embalse"]),
            "fuente_nivel": str(row["fuente_nivel"]),
            "fecha_nivel": str(row["fecha_nivel"]),
            "anomalia_pct": anom,
            "riesgo_climatico": r_clima,
            "riesgo_operativo": r_oper,
            "subcuencas_aporte": int(num_sub[idx])
        }

    vals = da_r.values.astype(float)
    # 6 bandas discretas claras (de sequía severa a muy húmedo)
    bounds_anom = [-100, -25, -12, -4, 4, 15, 100]
    colores_anom = [
        "#b91c1c",  # < -25%: Sequía severa (Rojo)
        "#f97316",  # -25% a -12%: Déficit moderado (Naranja)
        "#facc15",  # -12% a -4%: Levemente seco (Amarillo)
        "#e2e8f0",  # -4% a +4%: Normal climatológico (Gris/blanco neutro)
        "#10b981",  # +4% a +15%: Ligeramente húmedo (Verde esmeralda)
        "#1d4ed8"   # > +15%: Superávit / Muy húmedo (Azul)
    ]
    cmap_disc = ListedColormap(colores_anom)
    norm_disc = BoundaryNorm(bounds_anom, cmap_disc.N)

    rgba = cmap_disc(norm_disc(vals))
    # Dejar ligeramente translúcida la banda normal (-4% a +4%) para que no tape el relieve
    es_normal = (vals >= -4.0) & (vals <= 4.0)
    rgba[..., 3] = np.where(np.isnan(vals), 0.0, np.where(es_normal, 0.35, 0.88))
    plt.imsave("sequia_anomalia_6m.png", rgba)

    salida_json = {
        "fecha_emision": fecha_emision_str,
        "actualizado_utc": datetime.now(timezone.utc).strftime("%d/%m/%Y %H:%M UTC"),
        "bounds": {
            "west": float(min_lon),
            "south": float(min_lat),
            "east": float(max_lon),
            "north": float(max_lat)
        },
        "represas": resultados_represas
    }

    with open("datos_sequia_seas5.json", "w", encoding="utf-8") as f:
        json.dump(salida_json, f, ensure_ascii=False, indent=2)

    cuencas_export = gdf_captacion.copy()
    cuencas_export["id"] = represas["id"].values
    cuencas_export["nombre"] = represas["nombre"].values
    cuencas_export["geometry"] = cuencas_export.geometry.simplify(0.02, preserve_topology=True)
    cuencas_export.to_file("cuencas_captacion.geojson", driver="GeoJSON")

    print("Exportados sequia_anomalia_6m.png, datos_sequia_seas5.json y cuencas_captacion.geojson correctamente.")
else:
    print("Se omitió la actualización de SEAS5 porque Copernicus CDS no estuvo disponible. Se conservan los archivos actuales.")
    # ==========================================
# 5. DESCARGA LOCAL DE NOAA GFS (EVITA ERROR CORS)
# ==========================================
print("Descargando pronóstico diario NOAA GFS...")
try:
    ahora_gfs = datetime.now(timezone.utc)
    descargado = False
    for delta in range(0, 3):  # hoy, ayer, anteayer
        fecha_gfs = (ahora_gfs - timedelta(days=delta)).strftime("%Y%m%d")
        url_gfs = f"https://ftp.cpc.ncep.noaa.gov/GIS/gfs_0.25/gfs_precip_shp_tif_{fecha_gfs}.zip"
        r_gfs = requests.get(url_gfs, timeout=30)
        if r_gfs.ok and len(r_gfs.content) > 1000:
            with open("gfs_precip_latest.zip", "wb") as f:
                f.write(r_gfs.content)
            print(f"Descargado NOAA GFS ({fecha_gfs}) en gfs_precip_latest.zip")
            descargado = True
            break
    if not descargado:
        print("Aviso: No se encontró un archivo reciente de NOAA GFS. Se mantiene el respaldo.")
except Exception as e:
    print(f"Aviso NOAA GFS (se mantiene respaldo): {e}")
