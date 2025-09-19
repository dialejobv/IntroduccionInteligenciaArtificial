import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib
# Configurar el backend adecuado para VS Code
matplotlib.use('TkAgg')  # También puedes probar con 'Qt5Agg'

class DroneFormationPSO:
    def __init__(self, n_drones=15, max_iter=60):
        # Configuración del espacio aéreo
        self.bounds = [-8, 8]
        self.n_drones = n_drones
        self.max_iter = max_iter
        
        # La formación objetivo (un círculo)
        self.target_formation = self.create_circle_formation(radius=3, center=[0, 0])
        
        # Obstáculos a evitar
        self.obstacles = [
            {'center': np.array([-2, 1]), 'radius': 1.2},
            {'center': np.array([3, -2]), 'radius': 1.5},
            {'center': np.array([0, -3]), 'radius': 1.0}
        ]
        
        # Inicializar los drones en posiciones aleatorias
        self.drones = np.random.uniform(self.bounds[0], self.bounds[1], 
                                       (self.n_drones, 2))
        self.velocities = np.zeros((self.n_drones, 2))
        
        # Mejores posiciones personales y globales
        self.personal_best = self.drones.copy()
        self.personal_best_fitness = np.array([self.fitness(p, i) for i, p in enumerate(self.drones)])
        self.global_best = self.drones[np.argmin(self.personal_best_fitness)]
        self.global_best_fitness = np.min(self.personal_best_fitness)
        
        # Historial para la animación
        self.history = [self.drones.copy()]
        
    def create_circle_formation(self, radius, center, n_points=15):
        """Crear una formación circular de drones"""
        angles = np.linspace(0, 2*np.pi, n_points, endpoint=False)
        formation = []
        for angle in angles:
            x = center[0] + radius * np.cos(angle)
            y = center[1] + radius * np.sin(angle)
            formation.append(np.array([x, y]))
        return formation
    
    def fitness(self, position, drone_idx):
        """Función de aptitud: qué tan buena es una posición para un drone"""
        # 1. Distancia a la posición objetivo en la formación
        target_pos = self.target_formation[drone_idx]
        distance_to_target = np.sqrt(np.sum((position - target_pos)**2))
        
        # 2. Penalización por acercarse a obstáculos
        obstacle_penalty = 0
        for obstacle in self.obstacles:
            distance_to_obstacle = np.sqrt(np.sum((position - obstacle['center'])**2))
            if distance_to_obstacle < obstacle['radius']:
                # Gran penalización si está dentro del obstáculo
                obstacle_penalty += 100
            else:
                # Penalización menor si está cerca pero no dentro
                obstacle_penalty += max(0, 1/(distance_to_obstacle - obstacle['radius']) - 1)
        
        # 3. Penalización por colisionar con otros drones
        collision_penalty = 0
        for i, other_drone in enumerate(self.drones):
            if i != drone_idx:
                distance = np.sqrt(np.sum((position - other_drone)**2))
                if distance < 0.5:  # Distancia mínima segura entre drones
                    collision_penalty += 10 * (0.5 - distance)
        
        return distance_to_target + obstacle_penalty + collision_penalty
    
    def navigate(self):
        """Los drones navegan para formar la figura"""
        for iteration in range(self.max_iter):
            for i in range(self.n_drones):
                # Factores aleatorios para la exploración
                r1, r2 = np.random.rand(2)
                
                # Componentes de la velocidad:
                inertia = 0.8 * self.velocities[i]
                memory = 1.5 * r1 * (self.personal_best[i] - self.drones[i])
                social = 1.5 * r2 * (self.global_best - self.drones[i])
                
                # Actualizar velocidad y posición
                self.velocities[i] = inertia + memory + social
                self.drones[i] += self.velocities[i]
                
                # Mantener a los drones dentro del espacio aéreo
                self.drones[i] = np.clip(self.drones[i], self.bounds[0], self.bounds[1])
                
                # Evaluar la nueva posición
                current_fitness = self.fitness(self.drones[i], i)
                
                # Actualizar mejores posiciones (minimizando)
                if current_fitness < self.personal_best_fitness[i]:
                    self.personal_best[i] = self.drones[i]
                    self.personal_best_fitness[i] = current_fitness
                    
                    if current_fitness < self.global_best_fitness:
                        self.global_best = self.drones[i]
                        self.global_best_fitness = current_fitness
            
            # Guardar posición para la animación
            self.history.append(self.drones.copy())
            
            if (iteration + 1) % 10 == 0:
                print(f"Iteración {iteration+1}: Mejor aptitud = {self.global_best_fitness:.3f}")
        
        return self.global_best, self.global_best_fitness
    
    def visualize_navigation(self):
        """Visualizar la navegación de los drones"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Dibujar los obstáculos
        for obstacle in self.obstacles:
            circle = plt.Circle(obstacle['center'], obstacle['radius'], 
                               color='red', alpha=0.3, label='Obstáculos' if obstacle is self.obstacles[0] else "")
            ax.add_patch(circle)
        
        # Dibujar la formación objetivo
        target_x = [pos[0] for pos in self.target_formation]
        target_y = [pos[1] for pos in self.target_formation]
        ax.plot(target_x, target_y, 'go', markersize=8, label='Formación objetivo')
        
        # Inicializar los drones
        drones_plot = ax.scatter([], [], c='blue', edgecolors='black', 
                                s=50, label='Drones')
        best_drone_plot = ax.scatter([], [], c='red', edgecolors='black', 
                                    s=100, label='Mejor posición')
        
        ax.set_xlim(self.bounds)
        ax.set_ylim(self.bounds)
        ax.set_xlabel('Coordenada X')
        ax.set_ylabel('Coordenada Y')
        ax.set_title('Navegación de Drones en Formación con PSO')
        ax.legend()
        ax.grid(True)
        
        def update(frame):
            drones = self.history[frame]
            drones_plot.set_offsets(drones)
            
            # Encontrar el drone con mejor aptitud en este frame
            # Para mejorar el rendimiento, podríamos precalcular esto
            fitnesses = [self.fitness(d, i) for i, d in enumerate(drones)]
            best_idx = np.argmin(fitnesses)
            best_drone_plot.set_offsets([drones[best_idx]])
            
            return drones_plot, best_drone_plot
        
        ani = FuncAnimation(fig, update, frames=len(self.history), 
                           interval=200, blit=True, repeat=False)
        
        # Guardar la animación como archivo GIF
        try:
            ani.save('drones_animation.gif', writer='pillow', fps=5)
            print("Animación guardada como 'drones_animation.gif'")
        except Exception as e:
            print(f"No se pudo guardar la animación: {e}")
        
        # Mostrar la animación
        plt.show()

# Ejecutar la navegación de drones
drone_formation = DroneFormationPSO(n_drones=15, max_iter=40)
best_position, best_fitness = drone_formation.navigate()

print(f"\n¡Mejor posición encontrada: {best_position}")
print(f"Aptitud de la mejor posición: {best_fitness:.3f}")

# Mostrar la animación
drone_formation.visualize_navigation()