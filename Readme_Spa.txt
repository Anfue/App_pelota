# APP PELOTA - EJECUTAR Y PROBAR

## 1. Abrir la consola

Abre **Símbolo del sistema (CMD)** de Windows.

## 2. Entrar en la carpeta de APP PELOTA

Escribe:

    cd /d "E:\App pelota2"

Pulsa **Enter**.

## 3. Iniciar APP PELOTA

Escribe:

    python web\app.py

Pulsa **Enter**.

Si todo funciona correctamente aparecerá:

    APP PELOTA WEB V2
    Abre: http://127.0.0.1:5000

    * Running on http://127.0.0.1:5000

IMPORTANTE: deja esta ventana de la consola abierta mientras utilizas
APP PELOTA.

## 4. Abrir la aplicación

Abre Chrome y entra en:

    http://127.0.0.1:5000

## 5. Analizar un vídeo

En APP PELOTA:

1. Pulsa **Nuevo partido**.
2. Selecciona un vídeo.
3. Pulsa **Analizar partido**.
4. Espera a que termine el análisis.

No necesitas cambiar el nombre del vídeo ni copiarlo previamente a una
carpeta concreta.

## 6. Ver el resultado

Cuando termine el análisis aparecerá el vídeo junto con las estadísticas
disponibles.

Actualmente pueden mostrarse:

- jugadores detectados,
- equipo,
- posesión,
- toques de balón,
- estadísticas sincronizadas con el vídeo.

La velocidad y la distancia todavía están en desarrollo.

## 7. Cerrar APP PELOTA

Cuando termines:

1. Vuelve a la ventana de CMD.
2. Pulsa:

    CTRL + C

3. Cierra la consola.

## SI HAY UN ERROR

No borres ni modifiques archivos.

Copia el mensaje completo que aparece en la consola para poder revisar
el problema.