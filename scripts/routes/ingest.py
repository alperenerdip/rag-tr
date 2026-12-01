import logging
from fastapi import APIRouter, File, UploadFile, Depends, HTTPException
from typing import Annotated
from scripts.deps import get_ingestion_service
from scripts.services.ingest import IngestionService, FFile
from io import BytesIO
from scripts.services.ingest import IngestValidationError

router = APIRouter()

@router.post("/ingest")
def ingest(files: Annotated[list[UploadFile], File()], ingestion: IngestionService = Depends(get_ingestion_service)):
    try:
        fileList = []
        for file in files:
            fileList.append(FFile(file.filename, BytesIO(file.file.read())))

        results = ingestion.ingest(fileList)
            
        if len(results.succeeded) == len(fileList):
            return {
                "status": "success",
                "detail": f"{len(fileList)} adet dosya başarılı bir şekilde işlendi."
            }
        
        rejected_details, failed_details = [], []    
        if results.failed:
            for f in results.failed:
                failed_details.append({
                    "file_name": f.name,
                    "message": f.detail
                })
                        
        if results.rejected:
            for f in results.rejected:
                rejected_details.append({
                    "file_name": f.name,
                    "message": f.reason
                })
                
        if results.succeeded:
            return {
                "status": "warning",
                "message": f"Bazı dosyalar işlenemedi. ({len(results.rejected)} dosya reddedildi) - ({len(results.failed)} dosya işlenirken hata meydana geldi)",
                "succeeded_details": results.succeeded, 
                "rejected_details": rejected_details,
                "failed_details": failed_details
            }
                    
        
        response = {
            "status": "error",
            "message": f"{len(results.rejected)} dosya reddedildi - {len(results.failed)} dosya işlenirken hata meydana geldi",
            "rejected_details": rejected_details,
            "failed_details": failed_details
        }

        raise HTTPException(status_code=400, detail=response)

    
    except HTTPException:
        raise
    
    except IngestValidationError as err:
        raise HTTPException(status_code=413, detail=str(err))

    except Exception:
        logging.exception("/ingest endpointinde hata")
        raise HTTPException(status_code=500, detail="Bir şeyler ters gitti")