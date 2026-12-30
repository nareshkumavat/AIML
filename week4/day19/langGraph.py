from typing import TypedDict
from langgraph.graph import END, StateGraph

class State(TypedDict): #our shared whiteboard that is visible to all nodes
  number:int

def double(state: State)->dict: #Node as it returns dict
  boardnum= state["number"]
  newNum=boardnum*2
  print("In Double")
  print(newNum)
  return {"number":newNum}

def finish(state:State)->dict: # Node
  boardNum = state["number"]
  print("in finish")
  return { "number":boardNum}

def decision(state:State) ->str: #Edges that connect nodes
  if state["number"]<100:
    return "double"
  else:
    return "finish"

builder= StateGraph(State)
builder.add_node("double",double)
builder.add_node("finish",finish)

#setting entry point from where code will start 
builder.set_entry_point("double")
builder.add_conditional_edges(
    "double",
    decision,
    {"double": "double" , "finish":"finish"}
)

builder.add_edge("finish",END)

graph= builder.compile()

if __name__ == "__main__":
  result=graph.invoke(
      {"number":5}
  )