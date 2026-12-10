# ALGORITHM SUMMARY
# Assign each hall call to an available elevator (below max load, prioritizing elevators already travelling in the same direction as the call and selecting the closest one)
# If no compatible moving elevator is available, assign the call to the closest idle elevator.
# An elevator travelling upward continues serving upward calls along its route.
# An elevator travelling downward continues serving downward calls along its route.
# The elevator reverses direction when there are no more compatible calls in its current direction.

class CollectiveControlAgent:
    def __init__(self, num_elevators):
        '''
        Initialize the agent with the following attributes:
        - num_elevators: number of elevators in the environment
        - assignments: tracks what calls have been assigned to elevators
        '''
        
        self.num_elevators = num_elevators
        self.assignments = {}                   # dictionary to keep track of elevator assignments to calls, required for consistent dispatches

    def reset(self):
        '''
        Reset the agent's assignments at the beginning of an episode.
        '''
        self.assignments = {}

 
    def act(self, observation):
        '''
        Given an observation:
        - identify active hall calls (floors with waiting passengers)
        - identify available elevators
        - assign the closest elevator-call combinations (excluding calls that are currently being serviced)
        - generate and return the action list
            action list = list of integers length 2*num_elevators where each pair of numbers represents an elevator 
            [dispatch_target, elevator_direction]
            - dispatch_target: the floor to which the elevator is dispatched (between 1 and maxfloornumber=10)
            - elevator_direction: the direction in which the elevator should move (-1=down, 0=no direction, 1=up)
        '''
        
        # get active calls from the observation
        active_calls = get_active_calls(observation)
        
        
        # update assignments list to remove serviced calls and invalid assignments
        self.assignments = update_assignments(observation,self.assignments, active_calls)
        
        # assign new calls to elevators
        self.assignments = assign_calls(observation, active_calls, self.assignments, self.num_elevators)

        # generate action
        action = generate_action(observation, self.assignments, self.num_elevators)
        
        # # PRINT STATEMENTS FOR DEBUGGING   
        # print(f"Active Calls: {active_calls}")
        # print(f"Elevator Assignments: {self.assignments}")
        # print(f"Action List: {action}") 

        # for elevatorState in observation.ElevatorStates:
        #     print(
        #         f"Floor: {elevatorState.Floor}, "
        #         f"Maximum Floor: {elevatorState.MaximumFloor}, "
        #         f"Velocity: {elevatorState.Velocity}, "
        #         f"Maximum Speed: {elevatorState.MaximumSpeed}, "
        #         f"Direction: {elevatorState.Direction}, "
        #         f"Door State: {elevatorState.DoorState}, "
        #         f"Current Dispatch Target: {elevatorState.CurrentDispatchTarget}, "
        #         f"Dispatch Target Direction: {elevatorState.DispatchTargetDirection}, "
        #         f"Load Weight: {elevatorState.LoadWeight}, "
        #         f"Maximum Load: {elevatorState.MaximumLoad}, "
        #         f"Reserved Target Floors: {elevatorState.ReservedTargetFloors}, "
        #         f"Overloaded Alarm: {elevatorState.OverloadedAlarm}, "
        #         f"Door Is Opening: {elevatorState.DoorIsOpening}, "
        #         f"Door Is Closing: {elevatorState.DoorIsClosing}"
        #     )          
        return action
    
   
### HELPER FUNCTIONS 
def get_active_calls(observation):
    '''
    Given an observation, return a set of active calls: (floor, direction)
    '''
    
    # create an empty list to store active calls
    active_calls = []

    # add upward floors with direction = 1
    for floor in observation.RequiringUpwardFloors:
        call = (floor, 1)
        
        # check if it exists before adding for uniqueness
        if call not in active_calls:
            active_calls.append(call)

    # add downward floors with direction =-1
    for floor in observation.RequiringDownwardFloors:
        call = (floor, -1)
        
        # check if it exists before adding for uniqueness
        if call not in active_calls:
            active_calls.append(call)

    return active_calls

def update_assignments(observation, assignments, active_calls):
    """
    update assignments dictionary to remove calls that have already been serviced
    """
    
    # for key, value pair in assignments dictionary
    for call, elevator in list(assignments.items()):
    
        # remove assignments for calls that are no longer active (serviced)
        if call not in active_calls:
            del assignments[call]
            continue
            
        # validate existing assignments by deleting assignments that are no longer compatible with the elevator's current direction

        # get the elevator state from observation
        elevator_state = observation.ElevatorStates[elevator]
        call_floor, call_direction = call
        elevator_direction = elevator_state.Direction
                    
        # only validate elevators that have passengers (thus cannot reverse direction)
        # prevents assignment removal for idle elevators that are travelling towards a pickup 
        if elevator_state.ReservedTargetFloors:
 
            # elevator travelling upward
            if elevator_direction == 1:
                if call_direction != 1:
                    del assignments[call]

            # elevator travelling downward
            elif elevator_direction == -1:
                if call_direction != -1: 
                    del assignments[call]
            
    return assignments



def get_available_elevators(observation, call, num_elevators):
    '''
    Return 2 lists of elevators that can accept a call based on their current capacity, floor, and direction
    '''

    # initialize empty lists to store available elevators
    idle_elevators = []
    moving_available_elevators = []

    # get call floor and direction
    call_floor, call_direction = call

    # iterate through each elevator
    for elevator in range(num_elevators):

        # get the elevator state from observation
        elevator_state = observation.ElevatorStates[elevator]

        # elevator is available if less than max load (if not then skip elevator)
        if elevator_state.LoadWeight >= elevator_state.MaximumLoad:
            continue

        # get the current elevator floor, direction, velocity, and passenger drop off floors (reserved target floors)  
        elevator_floor = elevator_state.Floor
        elevator_direction = elevator_state.Direction
        elevator_velocity = elevator_state.Velocity
        elevator_reserved_floors = elevator_state.ReservedTargetFloors
        elevator_dispatch_direction = elevator_state.DispatchTargetDirection

        # if elevator is idle/not doing anything - zero velocity, doors closed, and has no reserved target floors
        if  abs(elevator_velocity) < 1e-3 and elevator_state.DoorState == 0 and not elevator_reserved_floors:
            idle_elevators.append(elevator) 
        
        # if elevator moving or if its in the process of dropping off passengers 
        elif abs(elevator_velocity) > 1e-3 or elevator_reserved_floors:

            # elevator travelling upward or going to travel upward after pickup
            if elevator_direction == 1: #or elevator_dispatch_direction == 1:
                # if call in same direction and the call floor is above the elevator's current floor
                if call_direction == 1 and call_floor > elevator_floor + 1e-3:
                    moving_available_elevators.append(elevator)
                    
            # elevator travelling downward or going to travel downward after pickup
            elif elevator_direction == -1: #or elevator_dispatch_direction == -1:
                # if call in same direction and the call floor is below the elevator's current floor
                if call_direction == -1 and call_floor < elevator_floor - 1e-3:
                    moving_available_elevators.append(elevator)               
                       
    return idle_elevators, moving_available_elevators



def assign_calls(observation, active_calls, assignments, num_elevators):
    '''
    Assign new hall calls to the most suitable available elevator.
    Prioritize elevators that are already moving in the same direction as the call, and select the closest compatible elevator.
    '''
    
    # identify new calls that have not been assigned
    unassigned_calls = []
    for call in active_calls:
        if call not in assignments:
            unassigned_calls.append(call)
            
    # assign new calls
    for call in unassigned_calls:

        # get available elevators for the call
        idle_elevators, moving_elevators = get_available_elevators(observation, call, num_elevators)

        # if no elevators are compatible with the call, skip to the next call
        if not idle_elevators and not moving_elevators:
            continue

        # get call floor and direction
        call_floor, call_direction = call
        
        # select the closest compatible elevator that is already moving in that direction
        if moving_elevators:
            selected_elevator = min(moving_elevators, key=lambda elevator: abs(observation.ElevatorStates[elevator].Floor - call_floor))

        # if no moving elevators are compatible, select the closest idle elevator
        else:
            selected_elevator = min(idle_elevators, key=lambda elevator: abs(observation.ElevatorStates[elevator].Floor - call_floor))

        assignments[call] = selected_elevator

    return assignments



def generate_action(observation, assignments, numElevators):
    """
    Convert elevator assignments into a LiftSim action
    """
    # initiate default action list of [-1, 0] which retains existing dispatch targets
    action = [-1, 0] * (numElevators)

    # for each elevator
    for elevator in range(numElevators):

        # get list of calls assigned to elevator
        assigned_calls = []
        
        # get state information for the elevator
        elevator_state = observation.ElevatorStates[elevator]
        
        # for each item in assignments dict
        for call, assigned_elevator in assignments.items():
            # if elevator matches add to list
            if assigned_elevator == elevator:
                assigned_calls.append(call)    
        
        
        # if a call was assigned to elevator, create action corresponding to call corresponding to lowest/highest floor 
        if assigned_calls:
            
            # get all upward and downward calls assigned to the elevator (should only be one or the other)
            upward_calls = [call for call in assigned_calls if call[1] == 1]
            downward_calls = [call for call in assigned_calls if call[1] == -1]

            upward_call = min(upward_calls, key=lambda call: call[0]) if upward_calls else None
            downward_call = max(downward_calls, key=lambda call: call[0]) if downward_calls else None

            candidates = [call for call in [upward_call, downward_call] if call is not None]

            assigned_call = min(candidates, key=lambda call: abs(call[0] - elevator_state.Floor))
            
            # assign closest compatible call 
            # assigned_call = min(assigned_calls, key=lambda call: abs(call[0] - elevator_state.Floor))
                        
            
            floor, direction = assigned_call
            
            # do not keep sending action if elevator already at the pickup floor (it will repeatedly reset the elevator open/door close and get stuck)
            # allows passengers to onboard/deboard before sending the next action
            if abs(elevator_state.Floor - floor) < 1e-3 and elevator_state.DoorState > 0:
                continue            

            # update action list at correct index
            action[2 * elevator] = floor
            action[2 * elevator + 1] = direction

    return action