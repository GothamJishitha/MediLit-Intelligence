
##for pdf file
# from src.document_processor import process_pdf

# Replace this with the path to a real research PDF
#file_path = "data/raw/sample.pdf"

#result = process_pdf(file_path)

#print("Filename:", result["filename"])
#print("Total pages:", result["total_pages"])

#for page in result["pages"][:2]:
 #   print(f"\n--- Page {page['page_number']} ---")
  #  print(page["text"][:500])


#for sample document file
#from src.document_processor import process_docx

#file_path = "data/raw/sample_doc.docx"

#result = process_docx(file_path)

#print("Filename:", result["filename"])
#print("File type:", result["file_type"])
#print("Total paragraphs:", result["total_paragraphs"])

#print("\nExtracted text:")
#print(result["text"][:1000])

                                     
#for text file
#from src.document_processor import process_txt

#file_path = "data/raw/text_sample.txt"

#result = process_txt(file_path)

#print("Filename:", result["filename"])
#print("File type:", result["file_type"])

#print("\nExtracted text:")
#print(result["text"])

#from src.document_processor import process_pdf

#result = process_pdf("data/raw/sample.pdf")

#print("First page text:")
#print(result["pages"][0]["text"])

#import re
#from src.document_processor import process_pdf

#result = process_pdf("data/raw/sample.pdf")

#first_page_text = result["pages"][0]["text"]

#import re
#years = re.findall(r"\b20\d{2}\b", first_page_text)


#print("Years found:", years)
#from src.document_processor import extract_pdf_metadata

#metadata = extract_pdf_metadata("data/raw/sample.pdf")

#print("Title:", metadata["title"])
#print("Authors:", metadata["authors"])
#print("Publication year:", metadata["publication_year"])

#import sqlite3

#
#papers = cursor.fetchall()

#for paper in papers:
    #print(paper)

#connection.close()

from src.database_manager import search_papers_by_year

results = search_papers_by_year(2025)

if results:
    for paper in results:
        print("Paper ID:", paper[0])
        print("Title:", paper[1])
        print("Authors:", paper[2])
        print("Publication year:", paper[3])
        print("----------------------")
else:
    print("No papers found for this year.")