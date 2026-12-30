from langchain_text_splitters import( 
    CharacterTextSplitter, RecursiveCharacterTextSplitter
)

text= """
The morning ferry from Oban to Mull always smelled faintly of diesel, wet wool, and cold Atlantic brine. Arthur stood near the stern railing, watching the wake churn into a pale turquoise ribbon against the slate-gray water of the Firth of Lorn. He had spent the past three weeks cataloging forgotten lighthouses along the western coast, a project funded by a small maritime heritage grant that barely covered his ferry tickets and damp bed-and-breakfast rooms. His notebook was already swollen with water-warped pages, ink smudges, and sketches of Fresnel lenses that had been replaced by automated LED beacons decades ago.

Across the deck, a group of birdwatchers argued quietly over whether a distant dark speck near the cliffs was a white-tailed eagle or merely a juvenile gannet riding the thermal updrafts. Meanwhile, in the lower lounge, an entirely different conversation was unfolding about the sudden collapse of regional kelp harvesting prices and how new synthetic polymers were replacing traditional alginates in pharmaceutical manufacturing. Marine biologists at the Scottish Association for Marine Science had recently published findings showing that unharvested kelp forests sequester significantly more carbon than previously modeled, prompting calls for strict coastal conservation zones that local crofters feared would restrict their traditional shoreline rights.

Further inland, away from the salt spray and coastal politics, the geology of the island shifted dramatically into terraced basalt plateaus formed by ancient Paleogene volcanic activity. Hikers traversing the Glen More pass often underestimated how quickly the Highland weather could turn, transforming a clear, sunlit ridge into a disorienting wall of freezing mist within minutes. Search and rescue volunteers on the island relied heavily on local knowledge of old drovers' tracks and peat bogs to locate stranded walkers before nightfall dropped temperatures below freezing.

Back on the ferry, the engine pitch deepened as the vessel slowed for its approach into Craignure pier, where a line of rusted delivery vans and a single bright red postal bus waited patiently beneath a sky threatening rain.

"""

# Fixed Chunking

fixed= CharacterTextSplitter(
    separator= "",
    chunk_size=120,
    chunk_overlap =0 
)

print("------------Fixed Chunking------------")


for i, chunk in enumerate(fixed.split_text(text),1):
    print(f"Chunk {i}")
    print(chunk)
    print("------------")


#Paragraph Chunking

paragraph = CharacterTextSplitter(
    separator= ".",
    chunk_size= 150,
    chunk_overlap=0
)
print("------------Paragraph Chunking------------")


for i, chunk in enumerate(paragraph.split_text(text),1):
    print(f"Chunk {i}")
    print(chunk)
    print("------------")


#Recursive Chunking
recursive = RecursiveCharacterTextSplitter(

    chunk_size= 150,
    chunk_overlap=20
)
print("------------Recursive Chunking------------")


for i, chunk in enumerate(recursive.split_text(text),1):
    print(f"Chunk {i}")
    print(chunk)
    print("------------")


# Semantic Chunking 

