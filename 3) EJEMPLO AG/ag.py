import numpy as np

# Parámetros
longitud_gen = 10
tam_poblacion = 8
tasa_mutacion = 0.2
generaciones = 10

# 1. Representación: Lista binaria de longitud fija
def crear_individuo():
    return np.random.randint(2, size=longitud_gen)

# 2. Inicializar población
poblacion = [crear_individuo() for _ in range(tam_poblacion)]
print("Población inicial:")
for i, ind in enumerate(poblacion):
    print(f"Individuo {i+1}: {ind}")

# 3. Función de aptitud (fitness): Contar unos
def aptitud(individuo):
    return sum(individuo)

# 4. Selección por torneo
def seleccionar(poblacion, aptitudes, k=3):
    seleccionados = np.random.choice(len(poblacion), k, replace=False)
    return poblacion[max(seleccionados, key=lambda i: aptitudes[i])]

# 5. Cruce: Punto único
def cruce(padre1, padre2):
    punto = np.random.randint(1, longitud_gen)
    hijo = np.concatenate([padre1[:punto], padre2[punto:]])
    return hijo

# 6. Mutación: Flip aleatorio
def mutar(individuo):
    if np.random.rand() < tasa_mutacion:
        gen = np.random.randint(longitud_gen)
        individuo[gen] = 1 - individuo[gen]  # Flip 0<->1
    return individuo

# Evolución
for gen in range(generaciones):
    # Evaluar aptitud
    aptitudes = [aptitud(ind) for ind in poblacion]
    
    # Seleccionar padres y crear nueva generación
    nueva_generacion = []
    for _ in range(tam_poblacion):
        padre1 = seleccionar(poblacion, aptitudes)
        padre2 = seleccionar(poblacion, aptitudes)
        hijo = cruce(padre1, padre2)
        hijo = mutar(hijo)
        nueva_generacion.append(hijo)
    
    poblacion = nueva_generacion
    
    # Mostrar progreso
    aptitud_mejor = max(aptitudes)
    print(f"\nGen {gen+1}: Mejor aptitud = {aptitud_mejor}")

# Resultado final
mejor_ind = max(poblacion, key=aptitud)
print(f"\nSolución óptima: {mejor_ind} (Aptitud: {aptitud(mejor_ind)})")