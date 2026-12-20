from typing import List, Union, Optional
import numpy as np


class Variable:
    def __init__(self, var_type: Union[type(float), type(int)], name: str=None):
        self.var_type = var_type
        self.name = name


class LinearConstraint:
    def __init__(self,
                 var_list: List[Variable],
                 coeffs: np.ndarray ,
                 lb: Optional[float],
                 ub: Optional[float],
                 name: Optional[str]):
        """
        Represents linear constraint of type lb <= \sum_i (var_i * coeff_i) <= ub
        :param var_list: List of variables
        :param coeffs: scalar coefficients of each variable
        :param lb: lower bounds
        :param ub: upper bounds
        :param name = name of the constraint
        """
        self.var_list = var_list
        self.coeffs = coeffs
        self.lb = lb
        self.ub = ub
        self.name = name

    # def add_to_solver(self, solver: Union[ortools.linear_solver.pywraplp]):
    #     if type(solver) is ortools.linear_solver.pywraplp:
    #         if self.ub is not None:
    #             solver.Add()
