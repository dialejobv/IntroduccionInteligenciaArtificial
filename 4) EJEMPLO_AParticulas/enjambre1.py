import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib
# Usar el backend adecuado para VS Code
matplotlib.use('TkAgg')  # O 'Qt5Agg' dependiendo de tu configuración

class OceanTreasurePSO:
    def __init__(self, n_divers=20, max_iter=50):
        # Configuración del "océano" (espacio de búsqueda)
        self.bounds = [-10, 10]
        self.n_divers = n_divers
        self.max_iter = max_iter
        
        # El "tesoro" está escondido en estas coordenadas (óptimo global)
        self.treasure_location = np.array([3.5, -2.8])
        
        # Inicializar los buceadores (partículas) en posiciones aleatorias
        self.divers = np.random.uniform(self.bounds[0], self.bounds[1], 
                                       (self.n_divers, 2))
        self.velocities = np.zeros((self.n_divers, 2))
        
        # Mejores posiciones personales y globales
        self.personal_best = self.divers.copy()
        self.personal_best_depth = np.array([self.depth(p) for p in self.divers])
        self.global_best = self.divers[np.argmin(self.personal_best_depth)]
        self.global_best_depth = np.min(self.personal_best_depth)
        
        # Historial para la animación
        self.history = [self.divers.copy()]
        
    def depth(self, position):
        """Función que simula la profundidad del océano (función objetivo)"""
        # Más negativo = más profundo = mejor (queremos encontrar el punto más profundo)
        distance_to_treasure = np.sqrt(np.sum((position - self.treasure_location)**2))
        return -distance_to_treasure  # Negativo porque queremos maximizar la profundidad
    
    def explore(self):
        """Los buceadores exploran el océano"""
        for iteration in range(self.max_iter):
            for i in range(self.n_divers):
                # Factores aleatorios para la exploración
                r1, r2 = np.random.rand(2)
                
                # Componentes de la velocidad:
                # 1. Inercia: tendencia a mantener la dirección actual
                # 2. Memoria: atracción hacia su mejor posición personal
                # 3. Social: atracción hacia la mejor posición global
                inertia = 0.7 * self.velocities[i]
                memory = 1.5 * r1 * (self.personal_best[i] - self.divers[i])
                social = 1.5 * r2 * (self.global_best - self.divers[i])
                
                # Actualizar velocidad y posición
                self.velocities[i] = inertia + memory + social
                self.divers[i] += self.velocities[i]
                
                # Mantener a los buceadores dentro del área de búsqueda
                self.divers[i] = np.clip(self.divers[i], self.bounds[0], self.bounds[1])
                
                # Evaluar la nueva posición
                current_depth = self.depth(self.divers[i])
                
                # Actualizar mejores posiciones
                if current_depth < self.personal_best_depth[i]:
                    self.personal_best[i] = self.divers[i]
                    self.personal_best_depth[i] = current_depth
                    
                    if current_depth < self.global_best_depth:
                        self.global_best = self.divers[i]
                        self.global_best_depth = current_depth
            
            # Guardar posición para la animación
            self.history.append(self.divers.copy())
            
            print(f"Iteración {iteration+1}: Mejor profundidad = {-self.global_best_depth:.3f}")
        
        return self.global_best, -self.global_best_depth
    
    def animate_search(self):
        """Crear una animación de la búsqueda"""
        fig, ax = plt.subplots()
        
        # Configurar el área de búsqueda
        x = np.linspace(self.bounds[0], self.bounds[1], 100)
        y = np.linspace(self.bounds[0], self.bounds[1], 100)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = self.depth(np.array([X[i, j], Y[i, j]]))
        
        # Dibujar el contorno del océano
        contour = ax.contourf(X, Y, -Z, levels=20, cmap='ocean', alpha=0.6)
        plt.colorbar(contour, label='Profundidad')
        
        # Marcar la ubicación del tesoro
        ax.plot(self.treasure_location[0], self.treasure_location[1], 
                'r*', markersize=15, label='Tesoro')
        
        # Inicializar los buceadores
        divers_plot = ax.scatter([], [], c='yellow', edgecolors='black', 
                                s=50, label='Buceadores')
        best_diver_plot = ax.scatter([], [], c='red', edgecolors='black', 
                                    s=100, label='Mejor posición')
        
        ax.set_xlim(self.bounds)
        ax.set_ylim(self.bounds)
        ax.set_xlabel('Coordenada X')
        ax.set_ylabel('Coordenada Y')
        ax.set_title('Búsqueda del Tesoro en el Océano con PSO')
        ax.legend()
        ax.grid(True)
        
        def update(frame):
            divers = self.history[frame]
            divers_plot.set_offsets(divers)
            
            # Encontrar el buceador más cercano al tesoro en este frame
            distances = [np.sqrt(np.sum((d - self.treasure_location)**2)) for d in divers]
            best_idx = np.argmin(distances)
            best_diver_plot.set_offsets([divers[best_idx]])
            
            return divers_plot, best_diver_plot
        
        ani = FuncAnimation(fig, update, frames=len(self.history), 
                           interval=800, blit=True, repeat=False)
        
        plt.show()
        return ani

# Ejecutar la búsqueda del tesoro
treasure_hunt = OceanTreasurePSO(n_divers=25, max_iter=30)
best_position, best_depth = treasure_hunt.explore()

print(f"\n¡Tesoro encontrado en la posición: {best_position}")
print(f"Profundidad del tesoro: {best_depth:.3f}")

# Mostrar la animación
animation = treasure_hunt.animate_search()