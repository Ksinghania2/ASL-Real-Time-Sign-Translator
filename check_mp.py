import mediapipe as mp
print("mp.solutions:", hasattr(mp, 'solutions'))
if hasattr(mp, 'solutions'):
    print("mp.solutions.hands:", hasattr(mp.solutions, 'hands'))
    
print("mp.hands:", hasattr(mp, 'hands'))

print("mp.tasks:", hasattr(mp, 'tasks'))
if hasattr(mp, 'tasks'):
    print("mp.tasks available submodules:", [x for x in dir(mp.tasks) if not x.startswith('_')])