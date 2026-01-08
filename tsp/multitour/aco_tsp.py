import math
import random
import time as tm
from tqdm import tqdm
from matplotlib import pyplot as plt
import networkx as nx
import matplotlib.cm as cm
import matplotlib.colors as colors
from matplotlib import animation
import numpy as np
from typing import Dict, List

from boustrophedon_cellular_decomposition.bcd import Cell
from boustrophedon_cellular_decomposition.graph import makeGraph, GraphType


random.seed(None)
class SolveTSPUsingACO:
    class Edge:
        def __init__(self, a, b, distance, initial_pheromone):
            self.a = a # One node of the edge
            self.b = b # Another node of the edge
            self.distance = distance # d_ij, d_ij=0 if there is no edge between i and j
            self.pheromone = initial_pheromone

    class Ant:
        def __init__(self, beta, num_cities, edges: dict[int, dict[int, "SolveTSPUsingACO.Edge"]], solver=None):
            self.beta = beta
            self.num_cities = num_cities
            self.edges = edges
            self.tour=[]
            self.length = 0.0
            self.solver = solver

        def _select_node(self):
            current = self.tour[-1]
            valid_nodes = [
                node for node, edge in self.edges[current].items()
                if node not in self.tour and edge.distance > 0
            ]
            if not valid_nodes:
                return None
            q= random.uniform(0.0, 1.0)
            if q>self.solver.q0:
                # Exploration
                return random.choice(valid_nodes)
            else:
                # Exploitation
                selected_node = None
                max_preference = -1.0
                for node in valid_nodes:
                    preference=self.edges[self.tour[-1]][node].pheromone * \
                            pow((1 / self.edges[self.tour[-1]][node].distance), self.beta)
                    if preference > max_preference:
                        max_preference = preference
                        selected_node = node
                return selected_node

        def find_tour(self, startNode: int = None):
            # startNode is a region ID (key), if None pick random key from edges
            # return True if ant completes a tour TSP for whole map, False otherwise
            if startNode is None:
                self.tour = [random.choice(list(self.edges.keys()))] # Ant start from a random node
            else:
                self.tour = [startNode]
            self.length=0.0
            while len(self.tour) < self.num_cities:
                next_node = self._select_node()
                if next_node is None: # Ant cannot complete the tour due to not having valid nodes to visit
                    return False
                self.length += self.edges[self.tour[-1]][next_node].distance
                self.edges[self.tour[-1]][next_node].pheromone *= (1.0 - self.solver.rho) # Local pheromone update with rho=0.1
                self.tour.append(next_node)
            # print(f"first: {self.tour[0]} \nlast: {self.tour[-1]}")
            if self.edges[self.tour[-1]][self.tour[0]].distance == 0:
                return False
            self.length += self.edges[self.tour[-1]][self.tour[0]].distance # Return to the starting node
            self.edges[self.tour[-1]][self.tour[0]].pheromone *= (1.0 - self.solver.rho)
            self.tour.append(self.tour[0])
            return True
        
        # WARNING
        # To be resolved after solving the nearest neighbor tour for the incomplete graph
        
        # def nearest_neighbor_distance(self, start_node):
        #     unvisited_nodes = [node for node in range(self.num_nodes) if node != start_node]
        #     current_node = start_node
        #     total_distance = 0.0
        #     while unvisited_nodes:
        #         nearest_node = min(unvisited_nodes, key=lambda node: self.edges[current_node][node].distance)
        #         total_distance += self.edges[current_node][nearest_node].distance
        #         current_node = nearest_node
        #         unvisited_nodes.remove(nearest_node)
        #     total_distance += self.edges[current_node][start_node].distance # Return to start
        #     return total_distance

    def __init__(self, mode='ACS', colony_size=10, alpha=0.1, beta=2,
                 rho=0.1, pheromone_deposit_weight=1.0, initial_pheromone=1.0, steps=100, regions_info: Dict[int, Cell]={}, q0=0.9, complete = False):
        self.mode = mode
        self.colony_size = colony_size
        self.alpha = alpha
        self.beta=beta
        self.rho = rho
        self.pheromone_deposit_weight = pheromone_deposit_weight
        self.initial_pheromone=initial_pheromone
        self.steps = steps
        self.num_cities = len(regions_info)
        self.regions_info = regions_info
        self.final_tours = []
        self.final_distance=float("inf")
        keys=[k for k in self.regions_info.keys() if k!=0]
        self.edges = {i: {j: self.Edge(i, j, 0, 0) for j in keys} for i in keys}
        if complete==True: cost = makeGraph(regions_info, GraphType.COMPLETED)
        else: cost = makeGraph(regions_info, GraphType.ADJACENCY)
        for i in keys:
            for j in keys:
                if ((i==j) or cost[i][j]==0 or cost[i][j]==float("inf")): continue
                e = self.Edge(i, j, cost[i][j], initial_pheromone)
                self.edges[i][j] = e
                
        self.ants = [self.Ant(beta, self.num_cities, self.edges, self) for _ in range(self.colony_size)]
        self.global_best_tour = None
        self.global_best_distance = float("inf")
        self.q0 = q0         

    def global_update_pheromone(self, tour, length_of_tour):
        if not tour:
            return
        for i in range(len(tour)-1):
            self.edges[tour[i]][tour[(i + 1) % len(tour)]].pheromone = (1.0 - self.alpha) * \
                self.edges[tour[i]][tour[(i + 1) % len(tour)]].pheromone + \
                self.alpha * (1 / length_of_tour)

    def _acs(self):
        for _ in range(self.steps):
            for index, ant in enumerate(self.ants):
                status = ant.find_tour()
                if not status: continue # Skip ants that couldn't complete a tour
                elif ant.length < self.global_best_distance:
                    self.global_best_tour = ant.tour
                    self.global_best_distance = ant.length
                else: continue # Skip ants that didn't improve the global best
            self.global_update_pheromone(self.global_best_tour, self.global_best_distance)
            
    def _acs_star(self):
        """Run multi-tour until coverage"""
        startNode = None
        while self.num_cities>0:
            # -----------------------------------
            # ACS ITERATIONS
            # -----------------------------------
            for _ in range(self.steps):
                for ant in self.ants:
                    status = ant.find_tour(startNode)

                    if not status:
                        if (self.global_best_distance == float("inf") or
                            len(ant.tour or []) > len(self.global_best_tour or [])):
                            self.global_best_distance = ant.length
                            self.global_best_tour = ant.tour
                        continue

                    if len(ant.tour) > len(self.global_best_tour or []):
                        self.global_best_tour = ant.tour
                        self.global_best_distance = ant.length
                    elif ant.length < self.global_best_distance:
                        self.global_best_tour = ant.tour
                        self.global_best_distance = ant.length

                if self.global_best_tour and len(self.global_best_tour) > 1:
                    self.global_update_pheromone(
                        self.global_best_tour,
                        self.global_best_distance
                    )

            if not self.global_best_tour:
                print("Không tìm được tour hợp lệ")
                break

            # -----------------------------------
            # COMMIT TOUR
            # -----------------------------------
            if self.final_tours:
                self.final_tours += self.global_best_tour[1:]
                self.final_distance += self.global_best_distance
            else:
                self.final_tours += self.global_best_tour
                self.final_distance = self.global_best_distance

            # mark covered regions
            covered = set(self.global_best_tour[:-1])
            print(f"cover regions: {self.global_best_tour}")
            self.regions_info = {
                label: region
                for label, region in self.regions_info.items()
                if label not in covered
            }
            self.num_cities=len(self.regions_info)
            if self.num_cities == 1:
                print("Không còn vùng nào cần bao phủ")
                break
            startNode = self.global_best_tour[-1]

            # -----------------------------------
            # REBUILD GRAPH (ONLY ACTIVE NODES)
            # -----------------------------------
            keys=[k for k in self.regions_info.keys() if k!=0]
            print(f"build complete graph on rest region: {keys}")

            self.edges = {i: {} for i in keys}
            cost = makeGraph(self.regions_info, GraphType.COMPLETED)
            for i in keys:
                for j in keys:
                    if ((i==j) or cost[i][j]==0 or cost[i][j]==float("inf")): continue
                    e = self.Edge(i, j, cost[i][j], self.initial_pheromone)
                    self.edges[i][j] = e

            self.ants = [
                self.Ant(self.beta, self.num_cities, self.edges, self)
                for _ in range(self.colony_size)
            ]

            self.global_best_tour = None
            self.global_best_distance = float("inf")

                

    def run(self):
        self._acs_star()
        res= []
        for i in range(len(self.final_tours) - 1):
            res.append((self.final_tours[i], self.final_tours[i+1]))
        return res, self.final_distance
    


