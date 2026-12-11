"""Small, dependency-free localisation helper for the Tkinter interface.

English strings are the source strings used in the code.  Keeping one source
language makes untranslated text obvious and lets contributors add another
language by extending :data:`TRANSLATIONS` without changing the widgets.
"""

from __future__ import annotations

from collections.abc import Iterator
import tkinter as tk


DEFAULT_LANGUAGE = "en"
LANGUAGES = {"en": "English", "es": "Español"}


TRANSLATIONS: dict[str, dict[str, str]] = {
    "es": {
        'Auto Design': 'Diseño automático',
        "Verified": "Verificado",
        "Mold fit": "Ajuste del molde",
        "Fit": "Ajuste",
        "Field limit": "Límite de campo",
        "Routing": "Recorrido",
        "Search finished without a verified design. Closest results kept.": "Búsqueda terminada sin un diseño verificado. Se conservaron los resultados más cercanos.",
        "N counts contour levels. Tk is the Tikhonov factor. Δ is peak field error. Only verified molds qualify.": "N indica niveles de contorno. Tk es el factor de Tikhonov. Δ es el error máximo del campo. Solo se aceptan moldes verificados.",
        "Finish with best": "Finalizar con el mejor",
        "Finishing the current candidate…": "Terminando el candidato actual…",
        "Inspect layer": "Inspeccionar capa",
        "Gap: {value:.2f} mm": "Separación: {value:.2f} mm",
        "{axis} groove: {h:g} × {w:g} mm (radial × tangential). Wire Ø {wire:g} mm, bare Ø {bare:g} mm.": "Surco de {axis}: {h:g} × {w:g} mm (radial × tangencial). Cable Ø {wire:g} mm, conductor desnudo Ø {bare:g} mm.",
        "{axis} ROI: {x:g} × {y:g} × {z:g} mm (semi-axes). Dotted rings mark the winding ends.": "ROI de {axis}: {x:g} × {y:g} × {z:g} mm (semiejes). Los anillos punteados marcan los extremos del bobinado.",
        "Choose gradient axes x, y or z.": "Selecciona al menos un eje de gradiente.",
        "Winding length must fit the cylinder height.": "La longitud del bobinado debe caber en el cilindro.",
        "Include this gradient direction in the design.": "Incluye esta dirección de gradiente en el diseño.",
        "Distance from the cylinder axis to the outside of this mold, in mm.": "Distancia del eje del cilindro al exterior de este molde, en mm.",
        "Length along the cylinder available for this winding, in mm.": "Longitud disponible para este bobinado a lo largo del cilindro, en mm.",
        "Distance from the center to the edge of the field evaluation region along X, in mm.": "Distancia del centro al borde de la región donde se evalúa el campo en X, en mm.",
        "Distance from the center to the edge of the field evaluation region along Y, in mm.": "Distancia del centro al borde de la región donde se evalúa el campo en Y, en mm.",
        "Distance from the center to the edge of the field evaluation region along Z, in mm.": "Distancia del centro al borde de la región donde se evalúa el campo en Z, en mm.",
        "Full end-to-end length of the mold shared by all selected axes, in mm.": "Longitud total del molde común a los ejes seleccionados, en mm.",
        "Outside diameter of the wire including insulation. Used to check winding clearance and groove fit.": "Diámetro exterior del cable con aislamiento. Se usa para comprobar la separación y el ajuste en el surco.",
        "Diameter of the metal conductor used to calculate electrical resistance.": "Diámetro del conductor metálico que se usa para calcular la resistencia eléctrica.",
        "Full radial dimension of the groove profile, in mm.": "Dimensión radial total del perfil del surco, en mm.",
        "Full width of the groove across the winding, in mm.": "Ancho total del surco en dirección transversal al bobinado, en mm.",
        "Radial spacing between the two groove layers of one winding, in mm.": "Separación radial entre las dos capas de surcos de un mismo bobinado, en mm.",
        "Minimum surface-to-surface gap between neighboring insulated turns on the same layer.": "Distancia mínima entre las superficies de espiras aisladas vecinas en la misma capa.",
        "Minimum surface-to-surface gap where insulated wires cross on different layers.": "Distancia mínima entre las superficies de los cables aislados que se cruzan en capas distintas.",
        "Minimum thickness of material left between separate grooves on the same layer.": "Espesor mínimo de material entre surcos distintos de una misma capa.",
        "Smallest allowed bend radius along the wire centerline, including the leads.": "Radio mínimo de curvatura del eje del cable, incluidos los terminales.",
        "Use two STL halves in mm as the mold for one selected gradient.": "Usa dos mitades STL en mm como molde de un solo gradiente.",
        "Build the mold from the entered cylinder dimensions.": "Genera el molde con las dimensiones introducidas del cilindro.",
        "Wire metal used to calculate resistance: copper (Cu), aluminum (Al) or silver (Ag).": "Metal usado para calcular la resistencia del cable: cobre (Cu), aluminio (Al) o plata (Ag).",
        "Largest allowed field deviation, as a percentage of the fitted field change from the ROI center to its edge.": "Desviación máxima del campo como porcentaje del cambio de campo ajustado entre el centro y el borde de la ROI.",
        "Minimum R² of the linear field fit inside the ROI. A value closer to 1 requires a more linear field.": "R² mínimo del ajuste lineal del campo dentro de la ROI. Un valor más cercano a 1 exige un campo más lineal.",
        "Add alignment keys between adjacent molds in a concentric assembly.": "Añade encajes de alineación entre moldes adyacentes del ensamble concéntrico.",
        "Mark the main magnetic field orientation on the mold.": "Marca la orientación del campo magnético principal en el molde.",
        "Run optional electrical extraction on the final conductor to estimate inductance and resistance.": "Ejecuta el cálculo eléctrico opcional del conductor final para estimar inductancia y resistencia.",
        "Choose the layer whose ROI and radial section are shown.": "Elige la capa cuya ROI y cuyo corte radial se muestran.",
        'Choose STL halves (mm)': 'Elegir mitades STL (mm)',
        'Generated cylinder': 'Cilindro generado',
        'Choose one axis and two STL halves.': 'Selecciona un eje y dos mitades STL.',
        'Geometry (mm)': 'Geometría (mm)',
        'Axis': 'Eje',
        'Outer radius': 'Radio exterior',
        'Winding length': 'Longitud del bobinado',
        'Wire and mold (mm)': 'Cable y molde (mm)',
        'Cylinder height': 'Altura del cilindro',
        'Insulated diameter': 'Diámetro con aislamiento',
        'Bare diameter': 'Diámetro del conductor desnudo',
        'Groove height': 'Altura del surco',
        'Groove width': 'Ancho del surco',
        'Layer gap': 'Separación entre capas',
        'Turn gap': 'Separación entre espiras',
        'Crossover gap': 'Separación en cruces',
        'Minimum groove wall': 'Pared mínima entre surcos',
        'Minimum bend radius': 'Radio mínimo de curvatura',
        'Max. peak error (%)': 'Error máximo (%)',
        'Minimum R²': 'R² mínimo',
        'Assembly keys': 'Encajes de ensamble',
        'B₀ marks': 'Marcas de B₀',
        'Design gradient': 'Diseñar gradiente',
        'Save design settings': 'Guardar configuración de diseño',
        'Load design settings': 'Cargar configuración de diseño',
        'Enter the design values to see the preview.': 'Introduce los valores de diseño para ver la vista previa.',
        'Complete the required design fields before running.': 'Completa los campos de diseño requeridos antes de ejecutar.',
        'Design needs revision': 'El diseño necesita revisión',
        'Diagnostic files kept in:\n{path}': 'Archivos de diagnóstico conservados en:\n{path}',
        'Winding geometry': 'Geometría del bobinado',
        'Wire clear': 'Cable sin interferencias',
        'Turns too close': 'Vueltas demasiado juntas',
        'Calculation failed': 'Falló el cálculo',
        'Unverified': 'Sin verificar',
        'needs_revision': 'necesita revisión',
        'This winding has not passed the wire clearance check. Run a new sweep or select a valid row.':
            'Este bobinado no ha pasado la comprobación de separación del cable. Ejecute otro barrido o seleccione una fila válida.',
        'No winding without interference was found. Try fewer levels, more winding space or another parameter range. All attempts were kept in:\n{path}':
            'No se encontró un bobinado sin interferencias. Pruebe menos niveles, más espacio de bobinado u otro rango de parámetros. Todos los intentos se conservaron en:\n{path}',
        "AutoGrad - MRI gradient coil design": "AutoGrad - Diseño de bobinas de gradiente MRI",
        "Settings": "Configuración",
        "Final conductor — FastHenry R: {resistance} Ω | L: {inductance} µH": "Conductor final — FastHenry R: {resistance} Ω | L: {inductance} µH",
        "Final conductor — FastHenry: {status}. {reason}": "Conductor final — FastHenry: {status}. {reason}",
        "unavailable": "no disponible",
        "disabled": "desactivado",
        "failed": "falló",
        "Language": "Idioma",
        "Output directory:": "Directorio de salida:",
        "Browse...": "Examinar...",
        "Tikhonov sweep": "Barrido Tikhonov",
        "Batch design": "Diseño en lote",
        "Design selected gradients": "Diseñar gradientes seleccionados",
        "Add aligned B₀ marks to selected gradients": "Añadir marcas B₀ alineadas a los gradientes seleccionados",
        "Reassign nearby crossings between radial layers": "Reasignar cruces cercanos entre capas radiales",
        "Select the gradients to generate. Radii and keys are recalculated for the selected set.":
            "Selecciona los gradientes que se generarán. Los radios y encajes se recalculan para el conjunto seleccionado.",
        "{axis}: excluded from batch": "{axis}: excluido del lote",
        "Select at least one gradient (X, Y or Z), without duplicates.":
            "Selecciona al menos un gradiente (X, Y o Z), sin repetir ejes.",
        "Generate gradients simultaneously (one process each)":
            "Generar gradientes en simultáneo (un proceso por gradiente)",
        "Shared dimensions": "Dimensiones compartidas",
        "ROI per gradient [mm]": "ROI por gradiente [mm]",
        "Spherical": "Esférico",
        "Show ROI:": "Mostrar ROI:",
        "Gradient": "Gradiente",
        "Inner gradient radius": "Radio interior del gradiente",
        "Outer gradient radius": "Radio exterior del gradiente",
        "Radii and gap include the complete gradient: mold, cable and groove. Plastic faces are shown separately.":
            "Los radios y el gap incluyen el gradiente completo: molde, cable y ranura. Las caras de plástico se muestran aparte.",
        "Use the inner radius of the innermost complete gradient, or the outer radius of the outermost complete gradient, including cable and groove.":
            "Usa el radio interior del gradiente completo más interno o el exterior del más externo, incluyendo cable y ranura.",
        "Gap = inner radius of the outer gradient minus outer radius of the inner gradient, including cable and groove. The crossing gap within each gradient is separate.":
            "Gap = radio interno del gradiente exterior menos radio externo del interior, incluyendo cable y ranura. El gap de cruces dentro de cada gradiente es independiente.",
        "{axis}: gradient {gradient_inner:.2f}–{gradient_outer:.2f} mm\nMold {inner:.2f}–{outer:.2f} mm · wall {wall:.2f} mm\nReal cable Ø {diameter:.2f} mm · Groove {height:.2f} × {width:.2f} mm":
            "{axis}: gradiente {gradient_inner:.2f}–{gradient_outer:.2f} mm\nMolde {inner:.2f}–{outer:.2f} mm · grosor {wall:.2f} mm\nCable real Ø {diameter:.2f} mm · Ranura {height:.2f} × {width:.2f} mm",
        "Separation between complete gradients: {gap:.2f} mm.":
            "Separación entre gradientes completos: {gap:.2f} mm.",
        "Inner mold radius": "Radio interior del conjunto",
        "Outer mold radius": "Radio exterior del conjunto",
        "Reference radius [mm]:": "Radio de referencia [mm]:",
        "The reference radius is too small for the selected gradients and gaps.":
            "El radio de referencia es demasiado pequeño para los gradientes y separaciones seleccionados.",
        "Gap between gradients [mm]:": "Separación entre gradientes [mm]:",
        "Cable Ø [mm]": "Ø cable [mm]",
        "Layer gap [mm]": "Gap capas [mm]",
        "Gradient dimensions [mm]": "Dimensiones por gradiente [mm]",
        "Mold outer radius": "Radio externo del molde",
        "Radius of the outer plastic surface, as in Pipeline. The mold radii determine the nesting order.":
            "Radio de la superficie externa de plástico, igual que en Pipeline. Los radios de los moldes determinan el orden de las capas.",
        "Mold gaps: {gaps}": "Separación entre moldes: {gaps}",
        "Mold outer radius must be finite and positive.": "El radio externo del molde debe ser finito y positivo.",
        "Each mold outer radius must exceed its wall thickness.":
            "El radio externo de cada molde debe ser mayor que el grosor de su pared.",
        "Adjacent mold walls overlap. Adjust the outer radii or the wall dimensions.":
            "Las paredes de los moldes vecinos se solapan. Ajusta los radios externos o el grosor de las paredes.",
        "Length": "Largo",
        "Real cable diameter": "Diámetro real del cable",
        "Groove height": "Altura de la ranura",
        "Groove width": "Ancho de la ranura",
        "Groove height must be finite and positive.": "La altura de la ranura debe ser finita y positiva.",
        "Groove width must be finite and positive.": "El ancho de la ranura debe ser finito y positivo.",
        "Wire diameter must be finite and positive.": "El diámetro del cable debe ser finito y positivo.",
        "The winding is centered at Z = 0 and uses this length before applying the winding length factor. All molds use the longest selected length.":
            "El bobinado se centra en Z = 0 y usa este largo antes de aplicar el factor de largo del bobinado. Todos los moldes usan el mayor largo seleccionado.",
        "Shared mold length: {length:.2f} mm. Dotted rings mark the winding mesh ends.":
            "Largo común de los moldes: {length:.2f} mm. Los anillos punteados marcan los extremos de la malla de bobinado.",
        "Gradient length must be finite and positive.": "El largo del gradiente debe ser finito y positivo.",
        "The ROI must fit inside the cylinder height.": "La ROI debe caber dentro del largo del cilindro.",
        "One reference radius fixes the set. Cable dimensions and crossings determine each mold thickness.":
            "Un radio de referencia define el conjunto. El cable y sus cruces determinan el grosor de cada molde.",
        "Use the inner radius of the innermost mold, or the outer radius of the outermost mold. All other radii are calculated.":
            "Usa el radio interior del molde más interno o el radio exterior del molde más externo. Los demás radios se calculan.",
        "Clearance between neighboring mold bodies. This is separate from the crossing gap inside each gradient.":
            "Separación entre los cuerpos de moldes vecinos. Es independiente del gap de cruces dentro de cada gradiente.",
        "Radial gap between cable crossings within this gradient. It contributes to this mold thickness.":
            "Separación radial entre los cruces de cable dentro de este gradiente. Se incluye en el grosor del molde.",
        "{axis}: mold {inner:.2f}–{outer:.2f} mm; wall {wall:.2f} mm\nGroove {height:.2f} × {width:.2f} mm; cable envelope {wire_inner:.2f}–{wire_outer:.2f} mm":
            "{axis}: molde {inner:.2f}–{outer:.2f} mm; grosor {wall:.2f} mm\nSurco {height:.2f} × {width:.2f} mm; envolvente {wire_inner:.2f}–{wire_outer:.2f} mm",
        "Suggested gap without radial overlap: {gap:.2f} mm.":
            "Separación sugerida sin solapar las envolventes: {gap:.2f} mm.",
        "Cable envelopes overlap radially. The final 3D check verifies the actual conductor clearance.":
            "Las envolventes de los cables se solapan radialmente. La comprobación 3D final verifica la separación real.",
        "Final key positions verified against the conductors.":
            "Posiciones finales de los encajes comprobadas con los conductores.",
        "Key positions are preliminary; the final design selects a clear location for each key.":
            "Los encajes son preliminares; el diseño final selecciona una ubicación libre para cada encaje.",
        "Free inner radius [mm]:": "Radio interior libre [mm]:",
        "Radial assembly clearance [mm]:": "Holgura radial entre bobinas [mm]:",
        "ROI Rx [mm]:": "ROI Rx [mm]:",
        "ROI Ry [mm]:": "ROI Ry [mm]:",
        "ROI Rz [mm]:": "ROI Rz [mm]:",
        "Layers: inner to outer": "Capas: de adentro hacia afuera",
        "Layer order:": "Orden de las capas:",
        "Automatic radii": "Radios automáticos",
        "Set three outer radii": "Definir tres radios externos",
        "Rext [mm]": "Rext [mm]",
        "Tikhonov": "Tikhonov",
        "Axis": "Eje",
        "Levels": "Niveles",
        "Automatic spacing reserves clearance for the cable and its crossings, including the portions outside the mold.":
            "La separación automática reserva holgura para el cable y sus cruces, incluidas las partes que sobresalen del molde.",
        "Assembly keys": "Encajes de montaje",
        "Generate anti-rotation keys": "Generar encajes que impidan la rotación",
        "Key axial length [mm]:": "Largo axial del encaje [mm]:",
        "Key width [mm]:": "Ancho del encaje [mm]:",
        "Key clearance per side [mm]:": "Holgura del encaje por lado [mm]:",
        "Extra space on each side of the key and at the axial stop. With 0.3 mm, a 4 mm key fits a 4.6 mm wide slot with a 0.3 mm axial gap. Adjust for your printer and material.":
            "Espacio adicional a cada lado de la pestaña y en el tope axial. Con 0,3 mm, una pestaña de 4 mm entra en una ranura de 4,6 mm de ancho con 0,3 mm de margen axial. Ajusta según tu impresora y material.",
        "Key clearance: {clearance:.2f} mm per side and at the axial stop.":
            "Holgura del encaje: {clearance:.2f} mm por lado y en el tope axial.",
        "Keys share the physical X/Y/Z frame. The gradients are never rotated to fit.":
            "Los encajes comparten la referencia física X/Y/Z. Los gradientes conservan su orientación al ensamblarse.",
        "Design Gx, Gy and Gz": "Diseñar Gx, Gy y Gz",
        "Concentric assembly preview": "Vista previa del conjunto concéntrico",
        "Field results:": "Resultados del campo:",
        "Radial section": "Corte radial",
        "Assembly: Z longitudinal": "Conjunto: Z longitudinal",
        "Maximum mold radius: {mold:.2f} mm. Total radius including cable: {cable:.2f} mm.":
            "Radio máximo del molde: {mold:.2f} mm. Radio total incluido el cable: {cable:.2f} mm.",
        "{axis}: mold {inner:.2f}–{outer:.2f}; cable {wire_inner:.2f}–{wire_outer:.2f} mm":
            "{axis}: molde {inner:.2f}–{outer:.2f}; cable {wire_inner:.2f}–{wire_outer:.2f} mm",
        "Inner to outer: {order}. B₀ {direction}. Preview shows dimensions; grooves require a design run.":
            "De adentro hacia afuera: {order}. B₀ {direction}. La vista muestra dimensiones; los surcos se calculan al diseñar.",
        "Batch: {axis} — {event}": "Lote: {axis} — {event}",
        "start": "iniciando",
        "complete": "completo",
        "The set is incomplete. Completed layers were kept in:\n{path}":
            "El conjunto está incompleto. Las capas terminadas se conservaron en:\n{path}",
        "Partial results in:\n{path}": "Resultados parciales en:\n{path}",
        "Select output directory": "Seleccionar directorio de salida",
        "Full pipeline": "Pipeline completo",
        "Gradient axis:": "Eje gradiente:",
        "Cylinder outer radius [mm]:": "Radio externo del cilindro [mm]:",
        "Cylinder height [mm]:": "Altura del cilindro [mm]:",
        "Ellipsoidal ROI (independent Rx, Ry, Rz)": "ROI elipsoidal (Rx, Ry, Rz independientes)",
        "ROI radius [mm]:": "Radio ROI [mm]:",
        "Levels (turns):": "Niveles (vueltas):",
        "Conductor diameter [mm]:": "Diámetro del conductor [mm]:",
        "Real cable diameter [mm]:": "Diámetro real del cable [mm]:",
        "Groove deformation A:": "Deformación del surco A:",
        "Groove deformation B:": "Deformación del surco B:",
        "Groove radial height [mm]:": "Altura radial del surco [mm]:",
        "Groove height [mm]:": "Altura del surco [mm]:",
        "Groove width [mm]:": "Ancho del surco [mm]:",
        "Cable and groove dimensions must be positive.": "Las dimensiones del cable y del surco deben ser positivas.",
        "Section A:": "Sección A:",
        "Section B:": "Sección B:",
        "Section N:": "Sección N:",
        "Conductor material:": "Material del conductor:",
        "Resistivity [ohm.m]:": "Resistividad [ohm.m]:",
        "Autogenerated hollow cylinder (1 piece)": "Cilindro hueco autogenerado (1 pieza)",
        "Custom printable STL (2 halves)": "STL personalizado para impresión (2 mitades)",
        "STL pair (assets/shells):": "Par STL (assets/shells):",
        "Radial trim (% cable height):": "Recorte radial (% alto del cable):",
        "Gap between layers [mm]:": "Separación entre capas [mm]:",
        "Add B₀ orientation marks to the shell": "Agregar marcas de orientación de B₀ al molde",
        "Add aligned B₀ marks to all three gradients": "Agregar marcas alineadas de B₀ a los tres gradientes",
        "B₀ marks share one azimuth. Final placement is checked against grooves and keys.":
            "Las marcas de B₀ comparten una posición angular. Su ubicación final se comprueba con los surcos y encajes.",
        "Presets": "Presets",
        "Save preset...": "Guardar preset...",
        "Load preset...": "Cargar preset...",
        "Save preset": "Guardar preset",
        "Load preset": "Cargar preset",
        "Preset saved": "Preset guardado",
        "Preset saved to:\n{path}": "Preset guardado en:\n{path}",
        "Invalid preset": "Preset inválido",
        "Steps": "Pasos",
        "Gradient (pyCoilGen)": "Gradiente (pyCoilGen)",
        "Advanced leads": "Leads avanzados",
        "Show advanced lead parameters": "Mostrar parámetros avanzados de leads",
        "Run pipeline": "Ejecutar pipeline",
        "Stop": "Detener",
        "Stopping...": "Deteniendo...",
        "Cylinder radial section": "Corte radial del cilindro",
        "3D view: shell + ROI": "Vista 3D: carcasa + ROI",
        "Pipeline output": "Salida del pipeline",
        "Clear": "Limpiar",
        "Standalone (one step)": "Standalone (un paso)",
        "Action:": "Acción:",
        "Axis (for wire):": "Eje (para wire):",
        "Levels (wire):": "Niveles (wire):",
        "Outer radius [mm]:": "Radio externo [mm]:",
        "Files": "Archivos",
        "Input STL:": "STL de entrada:",
        "Run step": "Ejecutar paso",
        "Select STL": "Seleccionar STL",
        "All files": "Todos los archivos",
        "Axis:": "Eje:",
        "Height [mm]:": "Altura [mm]:",
        "Levels:": "Niveles:",
        "Coarse points:": "Puntos gruesos:",
        "Fine adjustment": "Ajuste fino",
        "Simultaneous processes:": "Procesos simultáneos:",
        "1 = sequential": "1 = secuencial",
        "Processes must be an integer between 1 and {maximum}.":
            "La cantidad de procesos debe ser un entero entre 1 y {maximum}.",
        "Run sweep": "Ejecutar barrido",
        "Load previous CSV...": "Cargar CSV anterior...",
        "Use selected in Pipeline": "Usar selección en Pipeline",
        "Load previous sweep": "Cargar barrido anterior",
        "Invalid sweep": "Barrido inválido",
        "No sweep result selected": "No hay resultado de barrido seleccionado",
        "Select one result row first.": "Seleccione primero una fila de resultados.",
        "Results": "Resultados",
        "Phase": "Fase",
        "Slope": "Pendiente",
        "Mean error": "Error medio",
        "Missing directory": "Falta directorio",
        "Select an output directory first.": "Seleccione primero un directorio de salida.",
        "Invalid parameters": "Parámetros inválidos",
        "Failed: {error}": "Falló: {error}",
        "Done.\n{payload}": "Listo.\n{payload}",
        "No STL pair is selected in assets/shells.": "No hay un par STL seleccionado en assets/shells.",
        "Select a valid wire STL.": "Seleccione un STL de wire válido.",
        "Select a valid with-leads STL.": "Seleccione un STL with-leads válido.",
        "\n\nAreas with 3 or more cables: {count}. Maximum at one location: {maximum} cables.": "\n\nZonas con 3 o más cables: {count}. Máximo en un mismo lugar: {maximum} cables.",
        "Sweep": "Barrido",
        "Sweep complete": "Barrido completo",
        "Best slope: tk={tk} ({value:.4g} mT/(m.A))\nLowest error: tk={error_tk} ({error:.4g} %)\nCSV: {path}": "Mejor pendiente: tk={tk} ({value:.4g} mT/(m.A))\nMenor error: tk={error_tk} ({error:.4g} %)\nCSV: {path}",
        "No STL pairs in assets/shells (g_Na.stl + g_Nb.stl)": "Sin pares STL en assets/shells (g_Na.stl + g_Nb.stl)",
        "From STL: Rext {outer:.2f} mm  |  Rint {inner:.2f} mm  |  Height {height:.1f} mm": "Del STL: Rext {outer:.2f} mm  |  Rint {inner:.2f} mm  |  Altura {height:.1f} mm",
        "Could not measure the STL: {error}": "No se pudo medir el STL: {error}",
        "Invalid input": "Entradas inválidas",
        "Invalid geometry": "Geometría inválida",
        "Resistivity must be a positive number.": "La resistividad debe ser un número positivo.",
        "ROI outside / colliding with shell": "ROI fuera / colisionando con la carcasa",
        "Alert: {details}": "Alerta: {details}",
        "ROI inside bore (no collision)": "ROI dentro del bore (sin colisión)",
        "Thickness: {value:.2f} mm": "Grosor: {value:.2f} mm",
        "Trim: {value:.0f}%": "Recorte: {value:.0f}%",
        "● Cable Ø {value:.2f} mm": "● Cable Ø {value:.2f} mm",
        "No STL pair is selected. Place g_Na.stl / g_Nb.stl halves in assets/shells.": "No hay un par STL seleccionado. Coloque las mitades g_Na.stl / g_Nb.stl en assets/shells.",
        "The cylinder outer radius must be greater than cable semi-axis A.": "El radio externo del cilindro debe ser mayor que el semieje A del cable.",
        "The radius, cable height, and layer gap leave the autogenerated cylinder with no usable radial thickness.": "La combinación de radio, alto del cable y separación de capas deja el cilindro autogenerado sin espesor radial útil.",
        "The custom STL has Rint >= Rext; check the halves in assets/shells.": "El STL personalizado tiene Rint >= Rext; revise las mitades en assets/shells.",
        "Cable collision": "Colisión de cables",
        "Result discarded": "Resultado descartado",
        "The result was discarded, so leads and shell were not run.\n\nThe cable generated by pyCoilGen was kept for diagnosis at:\n{path}": "Se descartó el resultado y no se ejecutaron leads ni shell.\n\nEl cable generado por pyCoilGen se conserva para diagnóstico en:\n{path}",
        "Done.\nResults in:\n{path}": "Listo.\nResultados en:\n{path}",
        "Open field plots...": "Abrir gráficos del campo...",
        "Stopped. Partial output files were kept.": "Detenido. Se conservaron los archivos parciales.",
        "Field data": "Datos del campo",
        "Mesh and ROI preview use reduced samples.": "Vista de malla y ROI con muestreo reducido.",
    },
}


from halbach_coils.coilgen.field_plots import FIELD_PLOT_TRANSLATIONS_ES
TRANSLATIONS['es'].update(FIELD_PLOT_TRANSLATIONS_ES)


class Localizer:
    """Translate source strings and refresh ordinary Tk ``text`` options."""

    def __init__(self, language: str = DEFAULT_LANGUAGE):
        self.language = language

    def set_language(self, language: str) -> None:
        if language not in LANGUAGES:
            raise ValueError(f"Unsupported GUI language: {language}")
        self.language = language

    def translate(self, source: str, **values) -> str:
        template = TRANSLATIONS.get(self.language, {}).get(source, source)
        return template.format(**values) if values else template

    def refresh_widget_tree(self, root: tk.Misc) -> None:
        for widget in _walk_widgets(root):
            try:
                current = widget.cget("text")
            except (tk.TclError, AttributeError):
                continue
            if not hasattr(widget, "_i18n_source_text"):
                widget._i18n_source_text = current
            widget.configure(text=self.translate(widget._i18n_source_text))


def _walk_widgets(root: tk.Misc) -> Iterator[tk.Misc]:
    yield root
    for child in root.winfo_children():
        yield from _walk_widgets(child)
